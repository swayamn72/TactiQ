import unittest
from copy import deepcopy
from dataclasses import replace

from belief import LayoutBelief, public_shadow
from followup_headroom import OPENERS, open_round
from round_review import choose_from_sightings, review
from scenarios import committed_caller
from tactiq import Call, Sighting, play_round
from value_of_information import Options, episode, layout_key

OPTIONS = Options("approach-range", 5)


class BeliefTests(unittest.TestCase):
    def test_copied_follow_up_matches_review(self):
        arena = OPTIONS.arena()
        for seed in range(25):
            for opener in OPENERS.values():
                expected = review(episode(seed, "train", arena, 5), opener)[-1].winner
                game = episode(seed, "train", arena, 5)
                open_round(game, opener)
                if game.winner is None:
                    caller = committed_caller(choose_from_sightings(game.observe()))
                    game = play_round(deepcopy(game), caller)[-1]
                self.assertEqual(game.winner, expected)

    def test_shadows_share_no_hidden_state_with_the_real_round(self):
        game = episode(3, "train", OPTIONS.arena(), 5)
        shadow = public_shadow(game, ("B Site",) * 5)
        self.assertIsNot(shadow.rng, game.rng)
        self.assertEqual(shadow.arena.contact_probability, 0.0)
        self.assertTrue(all(d.zone == "B Site" for d in shadow.defenders))
        self.assertNotEqual([d.zone for d in game.defenders], [d.zone for d in shadow.defenders])

    def test_belief_ignores_defender_names(self):
        game = episode(11, "train", OPTIONS.arena(), 5)
        first, second = LayoutBelief.start(game), LayoutBelief.start(game)
        for _ in range(4):
            if game.winner is not None:
                break
            obs = game.step(Call.SOLO_A).attackers
            renamed = replace(obs, last_seen=tuple(
                Sighting(f"X{index}", s.zone, s.tick) for index, s in enumerate(reversed(obs.last_seen))
            ))
            first.update(Call.SOLO_A, obs)
            second.update(Call.SOLO_A, renamed)
        self.assertEqual(first.posterior(), second.posterior())

    def test_scouting_concentrates_belief_on_the_true_layout(self):
        arena, mass, count = OPTIONS.arena(), 0.0, 0
        for seed in range(40):
            game = episode(seed, "train", arena, 5)
            layout = layout_key(game)  # initial layout, before any rotation or elimination
            belief = LayoutBelief.start(game)
            open_round(game, Call.SOLO_B, belief)
            if game.winner is None:
                truth = belief.by_key().get(layout, 0.0)
                self.assertGreater(truth, 0.0)
                mass += truth
                count += 1
        self.assertGreater(mass / count, 0.5)


if __name__ == "__main__":
    unittest.main()
