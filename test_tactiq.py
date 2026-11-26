import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from random import Random
from scenarios import SCENARIOS, first_call, run_scenario
from training_cases import EVAL_CASES, TRAIN_CASES, advance, episode
from train_local import FEATURE_COUNT, Policy, Transition, assign_advantages, optimize
from wait_cases import SETUPS as WAIT_SETUPS, WAIT_CASES, revealed_call
from wait_diagnostic import LAYOUTS, trial

from tactiq import (
    DEFUSE_TICKS, PLANT_TICKS, ROUND_TICKS, SETUPS, SPIKE_TICKS,
    Call, Round, display, play, scripted_caller,
)


class SimulatorTests(unittest.TestCase):
    def test_wait_diagnostic_layouts_share_the_same_initial_observation(self):
        observations = [layout.start(7, 16, 3).observe() for layout in LAYOUTS]
        self.assertTrue(all(obs == observations[0] for obs in observations))
        self.assertEqual({trial(layout, 7, 16, 3).sighting for layout in LAYOUTS}, {0, 1, 2, 4})

    def test_wait_scenarios_hide_setup_until_first_sighting(self):
        case = WAIT_CASES["time-to-scout"]
        balanced, stacked = [replace(case, setups=(setup,)).start(7) for setup in WAIT_SETUPS]
        self.assertEqual(balanced.observe(), stacked.observe())
        self.assertEqual(revealed_call(advance(balanced, Call.HOLD)), Call.B)
        self.assertEqual(revealed_call(advance(stacked, Call.HOLD)), Call.A)

    def test_preplant_rotation_avoids_the_other_site_and_defender_spawn(self):
        game = WAIT_CASES["time-to-scout"].start(7)
        while game.planted_at is None and game.winner is None:
            obs = game.step(Call.B).attackers
            self.assertFalse(any(zone in ("A Site", "Defend Spawn") for _, zone in obs.teammates))

    def test_ppo_advantages_stop_at_round_boundaries(self):
        inputs = (1.0,) + (0.0,) * (FEATURE_COUNT - 1)
        rollout = [
            Transition(inputs, 0, 1 / 3, 0.25, 1, True),
            Transition(inputs, 1, 1 / 3, 0.50, -1, True),
        ]
        assign_advantages(rollout, next_value=0.75)
        self.assertEqual([item.target for item in rollout], [1.0, -1.0])

    def test_ppo_update_increases_probability_until_clipped(self):
        inputs = (1.0,) + (0.0,) * (FEATURE_COUNT - 1)
        policy = Policy([[0.0] * FEATURE_COUNT for _ in range(3)], [0.0] * FEATURE_COUNT)
        transition = Transition(inputs, 0, 1 / 3, 0, 1, True, advantage=1, target=1)
        for _ in range(8):
            optimize(policy, [transition], Random(7))
        probability = policy.probabilities(inputs)[0]
        self.assertGreaterEqual(probability, 0.4)
        optimize(policy, [transition], Random(7))
        self.assertEqual(policy.probabilities(inputs)[0], probability)

    def test_training_case_commit_matches_scripted_replay(self):
        case = SCENARIOS["early-stack"]
        for seed in range(12):
            for strategy, call in (("commit", Call.A), ("rotate", Call.B)):
                game = case.start(seed)
                result = advance(game, call)
                expected = run_scenario(case, strategy, seed)[-1]
                self.assertEqual(result, expected.attackers)
                self.assertEqual(game.winner, expected.winner)

    def test_training_and_evaluation_cases_are_disjoint(self):
        self.assertTrue(set(TRAIN_CASES).isdisjoint(EVAL_CASES))
        for split in ("train", "eval"):
            game = episode(7, split)
            self.assertEqual(game.frame(), episode(7, split).frame())
            before = game.tick
            advance(game, Call.HOLD)
            self.assertEqual(game.tick, before + 1)

    def test_same_sightings_lead_to_different_calls_under_time_pressure(self):
        early = SCENARIOS["early-stack"].start(7).observe()
        late = SCENARIOS["late-stack"].start(7).observe()
        self.assertEqual(
            [(s.player, s.zone, early.tick - s.tick) for s in early.last_seen],
            [(s.player, s.zone, late.tick - s.tick) for s in late.last_seen],
        )
        self.assertEqual(first_call("clock-aware", early), Call.B)
        self.assertEqual(first_call("clock-aware", late), Call.A)
        final = run_scenario(SCENARIOS["late-stack"], "rotate", 7)[-1]
        self.assertEqual(final.reason, "round clock expired")

    def test_stale_sighting_wait_is_recorded_before_commitment(self):
        frames = run_scenario(SCENARIOS["stale-sighting"], "clock-aware", 7)
        self.assertEqual(frames[1].call, Call.HOLD)
        self.assertEqual(frames[1].attackers.tick, frames[0].attackers.tick + 1)
        self.assertTrue(any(s.tick == frames[1].attackers.tick for s in frames[1].attackers.last_seen))

    def test_same_seed_replays_the_same_round(self):
        caller = scripted_caller("reactive")
        self.assertEqual(play(7, "a-heavy", caller), play(7, "a-heavy", caller))

    def test_hidden_setups_have_the_same_initial_attacker_view(self):
        a_heavy = Round(7, "a-heavy")
        b_heavy = Round(7, "b-heavy")
        self.assertEqual(a_heavy.observe(), b_heavy.observe())
        self.assertNotEqual(a_heavy.frame().defenders, b_heavy.frame().defenders)
        output = StringIO()
        with redirect_stdout(output):
            display(a_heavy.frame(), "attackers")
        self.assertNotIn("D1", output.getvalue())

    def test_reactive_caller_switches_after_observing_defenders(self):
        frames = play(7, "a-heavy", scripted_caller("reactive"))
        first_b = next(i for i, frame in enumerate(frames) if frame.call == Call.B)
        self.assertGreaterEqual(
            sum(s.zone == "A Site" for s in frames[first_b - 1].attackers.last_seen), 3
        )
        self.assertTrue(any(f.attackers.spike == "planted at B Site" for f in frames))

    def test_preplant_timeout(self):
        frames = play(7, "balanced", lambda obs: Call.HOLD)
        self.assertEqual(frames[-1].attackers.tick, ROUND_TICKS)
        self.assertEqual(frames[-1].reason, "round clock expired")

    def test_objective_can_be_defused_after_all_attackers_are_out(self):
        game = Round(7, "b-heavy")
        game.carrier.zone = "A Site"
        for defender in game.defenders:
            defender.zone = "B Site"
        for _ in range(PLANT_TICKS):
            game.step(Call.HOLD)
        self.assertEqual(game.planted_at, PLANT_TICKS)
        for attacker in game.attackers:
            attacker.alive = False
        game.defenders[0].zone = "A Site"
        for _ in range(DEFUSE_TICKS):
            game.step(Call.HOLD)
        self.assertEqual(game.reason, "Spike defused")

    def test_retake_waits_for_defenders_to_regroup(self):
        game = Round(7, "balanced")
        game.carrier.zone = "A Site"
        for defender in game.defenders:
            defender.zone = "B Site"
        game.defenders[0].zone = "Defend Spawn"
        for _ in range(PLANT_TICKS):
            game.step(Call.HOLD)
        for _ in range(3):
            game.step(Call.HOLD)
            self.assertFalse(game.retake_started)
            self.assertTrue(all(d.zone != "A Site" for d in game.defenders))
        game.step(Call.HOLD)
        self.assertTrue(game.retake_started)
        game.step(Call.HOLD)
        self.assertTrue(all(d.zone == "A Site" for d in game.defenders))

    def test_spike_detonates_at_deadline(self):
        game = Round(7, "b-heavy")
        game.carrier.zone = "A Site"
        for defender in game.defenders:
            defender.zone = "B Site"
        for _ in range(PLANT_TICKS):
            game.step(Call.HOLD)
        for attacker in game.attackers:
            attacker.alive = False
        for _ in range(SPIKE_TICKS):
            for defender in game.defenders:
                defender.zone = "B Site"
            game.step(Call.HOLD)
        self.assertEqual(game.tick, PLANT_TICKS + SPIKE_TICKS)
        self.assertEqual(game.reason, "Spike detonated")

    def test_rounds_terminate_across_setups_and_seeds(self):
        for setup in SETUPS:
            for strategy in ("A", "B", "reactive"):
                for seed in range(30):
                    with self.subTest(setup=setup, strategy=strategy, seed=seed):
                        frames = play(seed, setup, scripted_caller(strategy))
                        self.assertIn(frames[-1].winner, ("Attackers", "Defenders"))
                        self.assertLessEqual(frames[-1].attackers.tick, ROUND_TICKS + SPIKE_TICKS)


if __name__ == "__main__":
    unittest.main()
