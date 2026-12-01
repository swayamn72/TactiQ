import unittest

from followup_headroom import Decision
from followup_learning import ZONES, features, train

DECISION = Decision(
    "scout-b", (1.0, 0.5, 0.0), ("A Site",) * 5, 0, (True, False),
    ((("A Site",) * 5, 0.75), (("B Site",) * 5, 0.25)),
)


class FollowupLearningTests(unittest.TestCase):
    def test_belief_features_extend_the_plain_encoding(self):
        plain, belief = features(DECISION, False), features(DECISION, True)
        self.assertEqual(plain, [0.0, 0.0, 1.0, 1.0, 0.5, 0.0])
        self.assertEqual(belief[:len(plain)], plain)
        self.assertEqual(len(belief), len(plain) + len(ZONES) + 1)
        self.assertAlmostEqual(belief[len(plain)], 0.75)  # expected A Site defenders / 5
        self.assertAlmostEqual(belief[-1], 0.5)  # (A Site - B Site) / 5

    def test_ppo_learns_a_contextual_bandit_from_chosen_outcomes(self):
        # Site A wins when the first feature is on, site B otherwise.
        pool = [([1.0, 1.0], (True, False)), ([1.0, 0.0], (False, True))]
        model = train(pool, 3000, seed=1, lr=0.2)
        self.assertEqual(model.act([1.0, 1.0]), 0)
        self.assertEqual(model.act([1.0, 0.0]), 1)


if __name__ == "__main__":
    unittest.main()
