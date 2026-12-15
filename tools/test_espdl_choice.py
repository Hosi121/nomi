import unittest

from espdl_choice import verify_selection


class ChoiceTests(unittest.TestCase):
    def test_all_score_pairs_and_the_inclusive_threshold(self):
        verify_selection(bytes([64]) * 192 + bytes(64))

    def test_dead_or_inexact_branches_are_rejected(self):
        for table in [
            bytes(256),
            bytes([64]) * 256,
            bytes([127]) * 192 + bytes(64),
            bytes([64]) * 193 + bytes(63),
            bytes([64]) * 191 + bytes(65),
        ]:
            with self.assertRaisesRegex(ValueError, "inexact choice"):
                verify_selection(table)
