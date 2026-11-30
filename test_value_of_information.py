import sys
import unittest
from unittest.mock import patch

from map_curriculum import FRESH_LAYOUTS, geometry_episode
from value_of_information import CALLS, Start, best_call, fit, layout_key, main, measure


class ValueOfInformationTests(unittest.TestCase):
    def test_layout_key_recovers_an_evaluation_layout(self):
        keys = {tuple(sorted(layout.zones)) for layout in FRESH_LAYOUTS}
        for seed in range(20):
            self.assertIn(layout_key(geometry_episode(seed, "eval")), keys)

    def test_fit_picks_best_call_per_cell_and_breaks_ties_by_order(self):
        loses = (False,) * len(CALLS)
        only_b = tuple(index == 1 for index in range(len(CALLS)))
        starts = [Start(("x",), ("L",), only_b), Start(("x",), ("L",), loses), Start(("y",), ("L",), loses)]
        self.assertEqual(fit(starts, lambda start: start.observed), {("x",): 1, ("y",): 0})
        self.assertEqual(best_call([2, 3, 3]), 1)

    def test_oracle_is_scored_on_separate_seeds(self):
        report = measure("eval", 40, 1_000, 2_000)
        self.assertEqual(report.rounds, 40)
        self.assertLessEqual(report.layout_oracle, report.hindsight_bound)
        self.assertLessEqual(max(report.fixed_calls.values()), report.hindsight_bound)
        self.assertLessEqual(report.in_sample_oracle, 1.0)

    def test_overlapping_seed_ranges_are_rejected(self):
        argv = ["value_of_information.py", "--rounds", "10", "--calibration-seed", "100", "--seed", "105"]
        with patch.object(sys, "argv", argv), patch("sys.stderr"), self.assertRaises(SystemExit):
            main()


if __name__ == "__main__":
    unittest.main()
