"""Boundary and reachability tests for the illustrative Layer 3 rules."""

import math
import unittest

from utils.integrated_pages import _rule


class IntegratedDecisionRuleTests(unittest.TestCase):
    def test_all_six_output_combinations_are_reachable_and_described(self):
        rows = {
            (response, score): _rule(response, score)
            for response in ("no", "yes")
            for score in (2.0, 4.0, 6.0)
        }
        self.assertEqual(len(rows), 6)
        for result in rows.values():
            self.assertEqual(len(result), 3)
            self.assertTrue(all(result))
        self.assertEqual(rows[("yes", 2.0)][0], "Lower illustrative intention (<3)")
        self.assertEqual(rows[("no", 4.0)][0], "Middle illustrative intention (3 to <5)")
        self.assertTrue(rows[("yes", 6.0)][0].startswith("Higher illustrative intention"))

    def test_threshold_boundaries_are_non_overlapping_and_cover_scale(self):
        self.assertEqual(_rule("yes", 1.0)[0], "Lower illustrative intention (<3)")
        self.assertEqual(_rule("yes", math.nextafter(3.0, 1.0))[0], "Lower illustrative intention (<3)")
        self.assertEqual(_rule("yes", 3.0)[0], "Middle illustrative intention (3 to <5)")
        self.assertEqual(_rule("yes", math.nextafter(5.0, 1.0))[0], "Middle illustrative intention (3 to <5)")
        self.assertTrue(_rule("yes", 5.0)[0].startswith("Higher illustrative intention"))
        self.assertTrue(_rule("no", 7.0)[0].startswith("Higher illustrative intention"))

    def test_requested_decimal_boundaries(self):
        expected = {
            2.99: "Lower illustrative intention (<3)",
            3.00: "Middle illustrative intention (3 to <5)",
            4.99: "Middle illustrative intention (3 to <5)",
            5.00: "Higher illustrative intention (≥5)",
        }
        for score, expected_band in expected.items():
            with self.subTest(score=score):
                self.assertEqual(_rule("no", score)[0], expected_band)

    def test_out_of_scale_nonfinite_and_unknown_class_are_rejected(self):
        for score in (0.0, 8.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(score=score), self.assertRaises(ValueError):
                _rule("yes", score)
        with self.assertRaises(ValueError):
            _rule("maybe", 4.0)


if __name__ == "__main__":
    unittest.main()
