import unittest
from dataclasses import replace

from arena import Arena
from practice_view import briefing, practice_cases, ranking_feedback, replay_feedback
from round_review import Result, review
from tactiq import Call


class PracticeTests(unittest.TestCase):
    def test_briefing_does_not_reveal_recorded_call_or_outcome(self):
        for case in practice_cases():
            changed = replace(case, recorded_call="scout-b", recorded_outcome="loss")
            first = briefing(case.start(9000, Arena()).observe(), case.defenders_alive)
            second = briefing(changed.start(9000, Arena()).observe(), changed.defenders_alive)
            self.assertEqual(first, second)
            self.assertNotIn("Recorded", first)
            self.assertIn("Enemy sightings", first)

    def test_feedback_describes_selected_replay(self):
        for case in practice_cases():
            result = replay_feedback(review(case.start(9000, Arena()), Call.A))
            self.assertIn("committed to A", result)
            self.assertTrue("planted" in result or "without a plant" in result)

    def test_ranking_reports_changed_leader_and_counts_ties(self):
        profiles = {
            "uniform": {"commit-a": Result(wins=2), "commit-b": Result(wins=2)},
            "a-leaning": {"commit-a": Result(wins=1), "commit-b": Result(wins=3)},
            "b-leaning": {"commit-a": Result(wins=3), "commit-b": Result(wins=2)},
        }
        feedback = ranking_feedback(profiles, "commit-a")
        self.assertIn("changed", feedback)
        self.assertIn("2 of 3", feedback)
        self.assertIn("do not show a clear alternative", feedback)

    def test_ranking_reports_a_clear_paired_alternative(self):
        profiles = {
            "uniform": {"commit-a": Result(wins=2), "commit-b": Result(wins=30, won_only=28)},
            "a-leaning": {"commit-a": Result(wins=2), "commit-b": Result(wins=2)},
        }
        self.assertIn("clearly beat yours under uniform", ranking_feedback(profiles, "commit-a"))


if __name__ == "__main__":
    unittest.main()
