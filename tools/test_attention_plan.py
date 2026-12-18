"""Exercise the offline selector with complete and damaged phase grids."""

import unittest

from attention_plan import select


def replay(chip="esp32p4"):
    step = 24 if chip == "esp32p4" else 16
    samples = []
    for i in range(3):
        phases = {
            phase: {"visits": 8 if phase == "check" else 1}
            for phase in ("input", "qkv", "setup", "check", "output")
        }
        for tile in range(step, 5 * step, step):
            for name in ("query", "key"):
                phases[f"{name}{tile}"] = {
                    "visits": 1,
                    "elapsed_us": (100 if name == "key" else 120) + i,
                    "read_us": 0,
                    "write_us": 0,
                }
        phases[f"key{2 * step}"]["elapsed_us"] = [92, 84, 150][i]
        samples.append({"cores": 2, "parallel_jobs": 3, "stages": phases})
    return {
        "model": "attention",
        "chip": chip,
        "options": {"NOMI_MODEL_IO_PROFILE": "ON"},
        "bytes": {"output.bin": 1370 * 64 * 4},
        "samples": samples,
    }


class Plans(unittest.TestCase):
    def test_measured_median_and_exact_scratch_limit(self):
        p4 = replay()
        plan = select(p4, 2, 276288)
        self.assertEqual(
            plan["selected"],
            {
                "score_order": "key",
                "query_tile": 48,
                "scratch_bytes": 276288,
                "median_us": 92,
                "runs_us": [92, 84, 150],
            },
        )
        self.assertEqual(plan["k_stride"], 1374)
        self.assertEqual(len(plan["candidates"]), 8)
        self.assertIn(551424, [c["scratch_bytes"] for c in plan["candidates"]])
        self.assertEqual(select(p4, 2, 276287)["selected"]["query_tile"], 24)
        with self.assertRaisesRegex(ValueError, "minimum is 138144"):
            select(p4, 2, 138143)

    def test_ties_use_less_memory_and_s3_padding(self):
        s3 = replay("esp32s3")
        for sample in s3["samples"]:
            sample["stages"]["key32"]["elapsed_us"] = 101
        plan = select(s3, 2)
        self.assertEqual(plan["q_stride"], 1376)
        self.assertEqual(plan["selected"]["scratch_bytes"], 92160)
        self.assertIn(183936, [c["scratch_bytes"] for c in plan["candidates"]])

    def test_frontier_uses_the_fastest_fitting_time_and_an_inclusive_margin(self):
        p4 = replay()
        for sample in p4["samples"]:
            sample["stages"]["key72"]["elapsed_us"] = 80
            sample["stages"]["key48"]["elapsed_us"] = 100
        fastest = select(p4, 2)
        self.assertEqual([r["query_tile"] for r in fastest["frontier"]], [72, 48, 24])
        self.assertEqual(fastest["selected"]["query_tile"], 72)
        self.assertEqual(select(p4, 2, within_pct=1)["selected"]["query_tile"], 72)
        for margin, tile in ((0, 48), (0.99, 48), (1, 24)):
            plan = select(p4, 2, limit=276288, within_pct=margin)
            self.assertEqual(plan["selected"]["query_tile"], tile)
            self.assertEqual([r["query_tile"] for r in plan["frontier"]], [48, 24])
        for margin in (-1, float("nan"), float("inf")):
            with self.assertRaisesRegex(ValueError, "margin"):
                select(p4, 2, within_pct=margin)

    def test_every_candidate_on_every_boot_must_be_comparable(self):
        for field, value in (
            ("visits", 2),
            ("read_us", 55),
            ("write_us", 3),
            ("elapsed_us", 0),
            ("elapsed_us", -1),
            ("elapsed_us", True),
        ):
            p4 = replay()
            p4["samples"][-1]["stages"]["query96"][field] = value
            with self.assertRaisesRegex(ValueError, "query96"):
                select(p4, 2)
        p4 = replay()
        p4["samples"][0]["stages"]["check"]["visits"] -= 1
        with self.assertRaisesRegex(ValueError, "output checks"):
            select(p4, 2)
        del p4["samples"][0]["stages"]["query24"]
        with self.assertRaisesRegex(ValueError, "complete attention grid"):
            select(p4, 2)

    def test_target_and_output_shape_are_part_of_the_plan(self):
        for change in (
            {"model": "depth"},
            {"chip": "unknown"},
            {"options": {}},
            {"bytes": {"output.bin": 1370 * 64 * 4 + 1}},
        ):
            with self.assertRaises(ValueError):
                select({**replay(), **change}, 2)
        with self.assertRaisesRegex(ValueError, "no matching"):
            select(replay(), 1)
        p4 = replay()
        p4["samples"][1]["parallel_jobs"] = 0
        with self.assertRaisesRegex(ValueError, "parallel jobs"):
            select(p4, 2)
