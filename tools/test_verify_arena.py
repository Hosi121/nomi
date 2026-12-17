"""Regression and counterexample tests for the standalone placement checker."""

import unittest

from verify_arena import verify


def row(owner, start, length, reserved, first, last, offset=0):
    return {
        "owner": owner,
        "name": f"buf{start}",
        "start": start,
        "offset": offset,
        "length": length,
        "reserved": reserved,
        "first": first,
        "last": last,
    }


def plan():
    return {
        "unit": "f32",
        "capacity": 18,
        "peak_live": 16,
        "bindings": [
            row(0, 0, 8, 12, 0, 3),
            row(0, 2, 4, 0, 1, 2, offset=2),
            row(2, 12, 4, 4, 2, 3),
            row(3, 0, 16, 16, 4, 5),
        ],
    }


class ArenaTests(unittest.TestCase):
    def test_ordinary_quantized_plan_checks_nested_writes_and_projection_sources(self):
        arena = {"unit": "i8", "capacity": 32, "peak_live": 32,
                 "bindings": [row(0, 0, 16, 16, 0, 0), row(1, 16, 16, 16, 0, 1)]}
        src = {"start": 0, "len": 16}
        dst = {"start": 16, "len": 16}
        graph = {"arena_bytes": 32, "ops": [{"Transformer": {"LayerNorm": {"dst": dst}}}]}
        self.assertEqual(verify(arena, graph)["peak"], 32)
        with self.assertRaisesRegex(ValueError, "disagree on arena size"):
            verify(arena, {**graph, "arena_bytes": 31})
        dst["start"] = 17
        with self.assertRaisesRegex(ValueError, "destination out of bounds"):
            verify(arena, graph)
        dst["start"] = 16
        graph["ops"] = [{"Conv": {"src": src, "dst": dst}}]
        self.assertEqual(verify(arena, graph)["peak"], 32)
        src["start"] = 1
        with self.assertRaisesRegex(ValueError, "overlapping projection"):
            verify(arena, graph)
        src["start"] = 17
        with self.assertRaisesRegex(ValueError, "source out of bounds"):
            verify(arena, graph)

    def test_expanding_projection_requires_a_dead_prefix_and_a_full_row(self):
        for wide in (False, True):
            unit = 2 if wide else 1
            src = {"start": 0, "len": 320}
            dst = {"start": 0, "len": 640}
            values = {"start": 32, "len": 320}
            project = {
                "src": src, "dst": dst, "hwc": [1, 2, 160 // unit],
                "kernel": [1, 1], "pad": [0, 0], "stride": [1, 1], "groups": 1,
                "shifts": {"start": 0, "len": 320 // unit},
            }
            bias = {"kind": "Add", "left": dst, "right": {"Constant": values}, "dst": dst}
            graph = {"ops": [
                {"AddConstant": {"src": {"start": 320, "len": 320}, "dst": src, "values": values}},
                {"Wide": {"PackedConv": project}} if wide else {"Conv": project},
                {"Wide": {"Binary": bias}} if wide else {"AddConstant": {"src": dst, "dst": dst, "values": values}},
            ]}
            arena = {
                "unit": "i8", "capacity": 640, "peak_live": 640,
                "bindings": [row(0, 320, 320, 320, 0, 0), row(1, 0, 320, 320, 0, 0),
                             row(2, 0, 640, 640, 1, 3), row(2, 0, 640, 0, 2, 3)],
                "expansion": {"src": 1, "dst": 2, "last_read": 1},
                "bias_updates": [{"src": 2, "dst": 3, "last_read": 2}],
            }
            self.assertEqual(verify(arena, graph)["arena"], 640)
            with self.assertRaisesRegex(ValueError, "expansion differs"):
                verify({k: v for k, v in arena.items() if k != "expansion"}, graph)
            with self.assertRaisesRegex(ValueError, "lifetime mismatch"):
                verify({**arena, "expansion": {"src": 1, "dst": 2, "last_read": 2}}, graph)
            project["hwc"] = [1, 1, 320 // unit]
            with self.assertRaisesRegex(ValueError, "invalid saved row"):
                verify(arena, graph)
            project["hwc"] = [1, 4, 80 // unit]
            project["shifts"]["len"] //= 2
            with self.assertRaisesRegex(ValueError, "first output row"):
                verify(arena, graph)
            arena["bindings"].append(row(1, 0, 8, 0, 0, 0))
            with self.assertRaisesRegex(ValueError, "overwrite a view"):
                verify(arena)

    def test_private_bias_matches_graph_and_rejects_overlapping_readers(self):
        arena = {
            "unit": "i8", "capacity": 48, "peak_live": 48,
            "bindings": [row(0, 0, 16, 16, 0, 0), row(1, 16, 32, 32, 0, 2), row(1, 16, 32, 0, 1, 2)],
            "bias_updates": [{"src": 1, "dst": 2, "last_read": 1}],
        }
        scores = {"start": 16, "len": 32}
        bias = {"start": 4, "len": 8}
        graph = {"ops": [
            {"Conv": {"dst": scores}},
            {"AddConstant": {"src": scores, "dst": scores, "values": bias}},
        ]}
        self.assertEqual(verify(arena, graph)["arena"], 48)
        graph["ops"][1] = {"Wide": {"Binary": {
            "kind": "Add", "right": {"Constant": bias}, "left": scores, "dst": scores,
        }}}
        self.assertEqual(verify(arena, graph)["arena"], 48)
        with self.assertRaisesRegex(ValueError, "differ from the encoded graph"):
            verify({**arena, "bias_updates": []}, graph)
        bias["len"] = 3
        with self.assertRaisesRegex(ValueError, "bias period"):
            verify(arena, graph)
        bias["len"] = 8
        arena["bindings"].append(row(1, 16, 32, 0, 0, 1))
        with self.assertRaisesRegex(ValueError, "overwrite live view"):
            verify(arena, graph)

    def bands(self):
        # The output starts one row before the input. At step one its tail
        # replaces the first input row, which was consumed at step zero.
        arena = {
            "unit": "i8", "capacity": 48, "peak_live": 48,
            "bindings": [
                row(0, 16, 16, 16, 0, 0), row(1, 32, 16, 16, 0, 1),
                row(2, 0, 16, 16, 0, 2), row(3, 16, 16, 16, 1, 2),
            ],
            "bands": {
                "buffers": [
                    {"start": 16, "length": 32, "count": 2, "output": False},
                    {"start": 0, "length": 32, "count": 2, "output": True},
                ],
                "views": [[0, 1], [0, 1]],
            },
        }
        graph = {
            "input_bytes": 32, "outputs": [{"bytes": 32}],
            "ops": [
                {"PadCopy": {"src": {"start": i + 16, "len": 16}, "dst": {"start": i, "len": 16}}}
                for i in (0, 16)
            ],
        }
        return arena, graph

    def test_encoded_view_cannot_read_recycled_input_or_skip_a_write(self):
        arena, graph = self.bands()
        self.assertEqual(verify(arena, graph)["arena"], 48)
        graph["ops"][1]["PadCopy"]["src"]["start"] = 31
        with self.assertRaisesRegex(ValueError, "op 1: operand touches dead section"):
            verify(arena, graph)
        arena, graph = self.bands()
        graph["ops"][0]["PadCopy"]["dst"]["len"] = 15
        with self.assertRaisesRegex(ValueError, "unwritten output"):
            verify(arena, graph)

    def test_streamed_buffer_zero_must_be_written_before_use(self):
        def read(offset):
            return {"ReadInput": {"offset": offset, "dst": {"start": 16, "len": 16}}}

        arena = {
            "unit": "i8", "capacity": 32, "peak_live": 32,
            "bindings": [row(0, 0, 16, 16, 1, 2), row(1, 16, 16, 16, 0, 1)],
            "bands": {
                "streams_input": True,
                "buffers": [
                    {"start": 0, "length": 16, "count": 1, "output": True},
                    {"start": 16, "length": 16, "count": 1, "output": False},
                ],
                "views": [[1], [1, 0]],
            },
        }
        graph = {
            "input_bytes": 160, "arena_bytes": 32, "streams_input": True, "outputs": [{"bytes": 16}],
            "ops": [read(144), {"PadCopy": {"src": {"start": 16, "len": 16}, "dst": {"start": 0, "len": 16}}}],
        }
        self.assertEqual(verify(arena, graph)["peak"], 32)
        with self.assertRaisesRegex(ValueError, "mode mismatch"):
            verify(arena, {**graph, "streams_input": False})
        graph["ops"][0] = read(145)
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            verify(arena, graph)
        graph["ops"][0] = read(144)
        graph["ops"][0]["ReadInput"]["dst"]["start"] = 17
        with self.assertRaisesRegex(ValueError, "destination out of bounds"):
            verify(arena, graph)
        graph["ops"][0] = read(144)
        arena["bands"]["views"][1][0] = 0
        graph["ops"][1]["PadCopy"]["src"]["start"] = 0
        with self.assertRaisesRegex(ValueError, "read before write"):
            verify(arena, graph)

    def test_wide_binary_checks_tensor_lifetime_and_ignores_constant_bank(self):
        arena, graph = self.bands()
        copy = graph["ops"][1]["PadCopy"]
        binary = {"left": copy["src"], "right": {"Constant": {"start": 500, "len": 16}}, "dst": copy["dst"]}
        graph["ops"][1] = {"Wide": {"Binary": binary}}
        self.assertEqual(verify(arena, graph)["arena"], 48)
        for right in ({"Unknown": copy["src"]}, {"Tensor": None}, {"Constant": {"start": 0, "len": 0}}):
            binary["right"] = right
            with self.assertRaises(ValueError):
                verify(arena, graph)
        binary["right"] = {"Tensor": copy["src"]}
        arena["bands"]["views"][1] = [0, 0, 1]
        self.assertEqual(verify(arena, graph)["arena"], 48)
        binary["right"] = {"Tensor": {"start": 16, "len": 16}}
        with self.assertRaisesRegex(ValueError, "operand touches dead section"):
            verify(arena, graph)

    def test_check_band_ids_contiguity_and_output_lifetimes(self):
        arena, graph = self.bands()
        arena["bands"]["views"][0][0] = 1
        graph["ops"][0]["PadCopy"]["src"]["start"] = 0
        with self.assertRaisesRegex(ValueError, "read before write"):
            verify(arena, graph)
        arena, graph = self.bands()
        arena["bindings"][0]["length"] = 15
        with self.assertRaisesRegex(ValueError, "noncontiguous"):
            verify(arena)
        arena, graph = self.bands()
        arena["bindings"][3]["last"] = 1
        with self.assertRaisesRegex(ValueError, "output released early"):
            verify(arena)

    def test_peak_counts_reserved_bytes_once_and_allows_later_reuse(self):
        r = verify(plan())
        self.assertEqual((r["peak"], r["arena"], r["at"]), (64, 72, 2))
        self.assertEqual([b.index for b in r["largest"]], [0, 2])
        self.assertEqual(verify({**plan(), "unit": "i8"})["peak"], 16)

    def test_inclusive_lifetimes_report_the_first_collision_in_bytes(self):
        bad = plan()
        bad["bindings"][3]["first"] = 3
        with self.assertRaisesRegex(ValueError, r"op 3: #3 .* overlaps #0 .* bytes \[0, 48\)"):
            verify(bad)

    def test_bad_ownership_bounds_peak_and_malformed_input(self):
        for changes in (
            {"owner": -1},
            {"owner": 2},
            {"owner": 1},
            {"offset": 1},
            {"last": 6},
            {"length": 7},
            {"reserved": 1},
            {"first": 3},
            {"first": True},
        ):
            bad = plan()
            bad["bindings"][1].update(changes)
            with self.assertRaises(ValueError):
                verify(bad)
        for changes in (
            {"peak_live": 15},
            {"capacity": 14},
            {"unit": "invalid"},
            {"bindings": []},
            {"donations": [None]},
            {"shuffles": 1},
        ):
            with self.assertRaises(ValueError):
                verify({**plan(), **changes})

    def test_donation_requires_unused_tail_and_no_other_live_view(self):
        case = plan()
        case["bindings"][1] = row(0, 0, 8, 0, 2, 3)
        write = {"src": 0, "dst": 1, "last_read": 2, "start": 8, "length": 4}
        verify({**case, "donations": [write]})
        for changes in ({"last_read": 1}, {"length": 0}, {"start": 7}, {"length": 5}, {"src": 1}):
            with self.assertRaises(ValueError):
                verify({**case, "donations": [{**write, **changes}]})
        case["bindings"].append(row(0, 0, 2, 0, 1, 2))
        with self.assertRaisesRegex(ValueError, "overwrite live view #4"):
            verify({**case, "donations": [write]})

    def test_shuffle_scratch_is_independent_and_live_for_one_step(self):
        case = plan()
        case["bindings"][1] = row(0, 0, 8, 0, 2, 3)
        case["bindings"][2]["last"] = 2
        shuffle = {"src": 0, "dst": 1, "scratch": 2, "last_read": 2}
        verify({**case, "shuffles": [shuffle]})
        for changes in ({"last_read": 3}, {"scratch": 0}, {"scratch": 8}):
            with self.assertRaises(ValueError):
                verify({**case, "shuffles": [{**shuffle, **changes}]})
        case["bindings"][2]["last"] = 3
        with self.assertRaisesRegex(ValueError, "half-size scratch"):
            verify({**case, "shuffles": [shuffle]})
