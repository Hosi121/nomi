"""The three measurements must describe one image, model and set of responses."""

import hashlib
import struct
import unittest
from copy import deepcopy

import image_reuse


def fixture(model, request, output, elapsed, cache=None):
    blobs = {"model.bin": b"weights", "input.bin": request, "output.bin": output}
    if cache is not None:
        blobs["cache.bin"] = cache
    sample = {
        "elapsed_us": elapsed,
        "peak_rust_heap": 500,
        "model_read": 0 if cache else 7,
        "cores": 2,
        "files": []
        if cache is None
        else [
            {"file": 0, "read_bytes": 0},
            {"file": 8, "read_bytes": len(cache)},
        ],
    }
    return {
        "model": model,
        "chip": "esp32s3",
        "sdkconfig_sha256": "a" * 64,
        "emulator_sha256": "b" * 64,
        "firmware_sha256": "c" * 64,
        "options": {"NOMI_MODEL_IO_PROFILE": "ON"},
        "bytes": {k: len(v) for k, v in blobs.items()},
        "sha256": {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items()},
        "samples": [sample],
    }


class ImageReuse(unittest.TestCase):
    def setUp(self):
        pixels = bytes(32 * 32 * 3)
        points = struct.pack("<IIII", 3, 7, 19, 2)
        output = bytes(32 * 32 * 2)
        self.rgb = struct.pack("<8sII", b"SAMRGB02", 32, 2) + points + pixels
        self.cache = struct.pack("<8sIII", b"SAMMSK01", 32, 0, 123)
        encode = struct.pack("<8sI", b"SAMENC01", 32) + pixels
        request = struct.pack("<8sIII", b"SAMDEC01", 32, 2, 123) + points
        self.direct = fixture("sam", self.rgb, output, 500)
        self.encoded = fixture("sam", encode, self.cache, 800)
        self.replay = fixture("sam", request, output, 100, self.cache)
        self.sources = [self.direct, self.encoded, self.replay]

    def test_strictly_faster_after_including_one_cache_write(self):
        count = image_reuse.verify(*self.sources, self.rgb, self.cache)
        self.assertEqual(count, 2)
        result = image_reuse.estimate(*self.sources, count, 2)
        self.assertEqual(result["first_us"], 900)
        # The totals tie after two requests, so the third is the first win.
        self.assertEqual(result["payback"], 3)
        self.replay["samples"][0]["elapsed_us"] = 500
        self.assertIsNone(image_reuse.estimate(*self.sources, count, 2)["payback"])
        with self.assertRaisesRegex(ValueError, "missing 1-core"):
            image_reuse.estimate(*self.sources, count, 1)

    def test_reject_changed_input_output_cache_or_environment(self):
        for index, name in (
            (0, "input.bin"),
            (1, "model.bin"),
            (1, "input.bin"),
            (1, "output.bin"),
            (2, "cache.bin"),
            (2, "input.bin"),
            (2, "output.bin"),
        ):
            with self.subTest(source=index, name=name), self.assertRaises(ValueError):
                sources = deepcopy(self.sources)
                sources[index]["sha256"][name] = "0" * 64
                image_reuse.verify(*sources, self.rgb, self.cache)
        for name in (
            "chip",
            "model",
            "firmware_sha256",
            "sdkconfig_sha256",
            "emulator_sha256",
            "options",
        ):
            with self.subTest(field=name), self.assertRaisesRegex(ValueError, name):
                sources = deepcopy(self.sources)
                sources[1][name] = "other"
                image_reuse.verify(*sources, self.rgb, self.cache)
        self.replay["samples"].append(deepcopy(self.replay["samples"][0]))
        for counter in self.replay["samples"][-1]["files"]:
            counter["read_bytes"] += 1
            with self.assertRaisesRegex(ValueError, "model traffic"):
                image_reuse.verify(*self.sources, self.rgb, self.cache)
            counter["read_bytes"] -= 1

    def test_derived_requests_bind_actual_point_order(self):
        changed = self.rgb[:16] + self.rgb[24:32] + self.rgb[16:24] + self.rgb[32:]
        self.direct["sha256"]["input.bin"] = hashlib.sha256(changed).hexdigest()
        with self.assertRaisesRegex(ValueError, "input.bin"):
            image_reuse.verify(*self.sources, changed, self.cache)
        one = b"SAMRGB01" + self.rgb[8:12] + self.rgb[24:]
        _, request, count, size = image_reuse.fastsam(one, self.cache)
        self.assertEqual((request[20:], count, size), (self.rgb[24:32], 1, 1024))

    def test_efficient_sam_embedding_and_point_order(self):
        dims = struct.pack("<III", 16, 12, 64)
        pixels = bytes(16 * 12 * 3)
        query = struct.pack("<Iffi", 1, 4.0, 5.5, 1)
        output = bytes(12 + 3 * 24)
        rgb = b"ESAMRGB1" + dims + struct.pack("<I", 1) + pixels + query
        cache = b"ESAMEMB1" + dims + bytes(4 + 4 * 4 * 256 * 4)
        direct = fixture("promptsam", rgb, output, 25)
        enc = fixture("promptsam", b"ESAMENC1" + dims + bytes(4) + pixels, cache, 23)
        req = b"ESAMDEC1" + struct.pack("<I", 1) + cache + query
        replay = fixture("promptsam", req, output, 3)
        self.assertEqual(image_reuse.verify(direct, enc, replay, rgb, cache), 1)
        wrong = fixture("promptsam", req[:-1] + b"X", output, 3)
        with self.assertRaisesRegex(ValueError, "input.bin"):
            image_reuse.verify(direct, enc, wrong, rgb, cache)
