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
