import hashlib
import unittest
from random import Random

from arena import Arena
from map_curriculum import geometry_episode
from round_review import BRANCHES, review
from rules import RULES, arena_for
from tactiq import Call, Round, threatened_site

# Outcomes of 40 seeds x 2 splits x 5 review calls under the accepted v1
# rules, fixed before the v2 dynamics were added (commit 72e0681).
V1_FINGERPRINT = "dd64203492ee17ceb160f9647a85b6f35f1b6170a94a27859aefa6f67641f0ed"


class RulesTests(unittest.TestCase):
    def test_v1_reproduces_the_accepted_simulator(self):
        digest = hashlib.sha256()
        for seed in range(40):
            for split in ("train", "eval"):
                for call in BRANCHES.values():
                    frames = review(geometry_episode(seed, split), call)
                    last = frames[-1]
                    digest.update(
                        f"{seed}{split}{call.value}{len(frames)}{last.winner}{last.reason}"
                        f"{last.defenders}{last.attackers.teammates}".encode()
                    )
        self.assertEqual(digest.hexdigest(), V1_FINGERPRINT)
        self.assertEqual(RULES["v1"], Arena())

    def test_crossfire_shifts_contest_odds_up_to_the_cap(self):
        arena = arena_for("crossfire", contact_probability=1.0, holding_advantage=0.0)

        def attacker_wins(support: int) -> int:
            rng = Random(3)
            return sum(arena.contest(rng, False, False, support, 0) == "defender" for _ in range(4000))

        even, one, capped = attacker_wins(0), attacker_wins(1), attacker_wins(4)
        self.assertAlmostEqual(even / 4000, 0.5, delta=0.03)
        self.assertAlmostEqual(one / 4000, 0.6, delta=0.03)
        self.assertAlmostEqual(capped / 4000, 0.7, delta=0.03)

    def test_threatened_site_follows_the_sighted_attackers(self):
        self.assertEqual(threatened_site(["B Entry", "B Entry"]), "B Site")
        self.assertEqual(threatened_site(["A Entry", "West"]), "A Site")

    def test_rotation_waits_for_delay_and_keeps_one_anchor(self):
        game = Round(5, "balanced", arena_for("rotations"))
        before = {p.name: p.zone for p in game.defenders}
        game.rotation_site, game.rotate_at = "B Site", game.tick + 2
        game.step(Call.HOLD)
        self.assertEqual({p.name: p.zone for p in game.defenders}, before)
        game.step(Call.HOLD)
        moving = [p for p in game.defenders if p.alive and p.next_zone is not None]
        anchored = [p for p in game.defenders if p.alive and p.zone == "A Site" and p.next_zone is None]
        self.assertTrue(moving)
        self.assertEqual(len(anchored), 1)

    def test_v2_rounds_finish_with_one_winner(self):
        for seed in range(30):
            for call in BRANCHES.values():
                game = geometry_episode(seed, "train")
                game.arena = RULES["v2"]
                self.assertIn(review(game, call)[-1].winner, ("Attackers", "Defenders"))

    def test_unknown_rule_set_is_rejected(self):
        with self.assertRaises(ValueError):
            arena_for("v3")


if __name__ == "__main__":
    unittest.main()
