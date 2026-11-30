import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from random import Random
from diagnostic_curriculum import (
    diagnostic_episode, revealed_episode, scouting_script, strong_scouting_script,
)
from scenarios import SCENARIOS, first_call, run_scenario
from training_cases import EVAL_CASES, TRAIN_CASES, advance, episode
from train_local import FEATURE_COUNT, Policy, Transition, assign_advantages, optimize
from scouting_sweep import clock_only, score
from generalization import LAYOUTS as GENERALIZATION_LAYOUTS, evidence
from map_curriculum import (
    BROAD_LAYOUTS, FRESH_LAYOUTS, RESERVED_LAYOUTS, TRAIN_LAYOUTS, site_features,
    start_map_round, travel_caller,
)
from probe_benchmark import fallback_signal, scout_until_report
from probe_costs import trial as cost_trial
from wait_cases import SETUPS as WAIT_SETUPS, WAIT_CASES, revealed_call
from wait_diagnostic import LAYOUTS, STRONG_LAYOUTS, trial

from tactiq import (
    DEFUSE_TICKS, PLANT_TICKS, ROUND_TICKS, SETUPS, SPIKE_TICKS,
    Call, Round, display, play, scripted_caller,
)


class SimulatorTests(unittest.TestCase):
    def test_probe_cost_controls_keep_clock_and_site_matched(self):
        layout = FRESH_LAYOUTS[0]
        solo = cost_trial(layout, 7, "Mid", 22, Call.SOLO_B, Call.A)
        split = cost_trial(layout, 7, "Mid", 22, Call.SPLIT_B, Call.A)
        self.assertEqual(solo.ticks, split.ticks)
        self.assertEqual(solo.immediate, split.immediate)
        self.assertEqual(solo.hold, split.hold)
        self.assertEqual(solo.clock_only, solo.hold)
        self.assertEqual(solo.before_scout_commit.carrier_zone, "Mid")
        self.assertEqual(split.before_scout_commit.carrier_zone, "A Entry")
        self.assertEqual(
            split.before_hold_commit.carrier_travel - split.before_scout_commit.carrier_travel,
            split.ticks,
        )

    def test_split_scout_moves_carrier_toward_fallback_and_returns_both_views(self):
        game = start_map_round(FRESH_LAYOUTS[0], 7, 22, "Mid", 7)
        obs, early, lost = scout_until_report(game, Call.SPLIT_A, "Mid")
        self.assertFalse(early or lost)
        self.assertEqual(obs.scout_zone, "A Entry")
        self.assertEqual(dict(obs.teammates)["A1"], "B Entry")
        self.assertEqual(dict(obs.teammates)["A3"], "B Entry")
        self.assertEqual(obs.visible_sites, ("A Site", "B Site"))
        self.assertEqual(fallback_signal(obs)[0], (-1, 1))
        self.assertTrue(all(report.zone == "A Site" for report in obs.scout_reports))
        self.assertIsNone(game.planted_at)

    def test_solo_scout_reports_before_arrival_and_team_can_commit(self):
        game = start_map_round(RESERVED_LAYOUTS[0], 7, 22, "Mid", 7)
        start = game.observe()
        obs, early, lost = scout_until_report(game, Call.SOLO_A, "Mid")
        self.assertTrue(early)
        self.assertEqual(obs.scout, "A2")
        self.assertEqual(obs.scout_zone, "Courtyard")
        self.assertEqual(dict(obs.teammates)["A1"], "Mid")
        self.assertEqual(dict(obs.teammates)["A3"], "Mid")
        self.assertLess(obs.time_left, start.time_left)
        self.assertTrue(obs.scout_reports)
        self.assertTrue(all(report in obs.last_seen for report in obs.scout_reports))
        self.assertIsNone(game.planted_at)
        final = advance(game, Call.B)
        self.assertIsNotNone(game.winner)
        self.assertIsNone(final.scout)

    def test_solo_scout_reports_survive_elimination_without_auto_replacement(self):
        game = start_map_round(RESERVED_LAYOUTS[0], 0, 22, "Mid", 7)
        obs, early, lost = scout_until_report(game, Call.SOLO_A, "Mid")
        self.assertTrue(early and lost)
        self.assertIsNone(dict(obs.teammates)[obs.scout])
        next_obs = advance(game, Call.SOLO_B)
        self.assertEqual(next_obs.scout, obs.scout)
        self.assertTrue(all(report in next_obs.last_seen for report in obs.scout_reports))
        self.assertEqual(dict(next_obs.teammates)["A3"], "Mid")

    def test_solo_scout_can_change_destination_between_ticks(self):
        game = start_map_round(FRESH_LAYOUTS[0], 7, 22, "Mid", 7)
        first = advance(game, Call.SOLO_A)
        for _ in range(4):
            redirected = advance(game, Call.SOLO_B)
        self.assertEqual(redirected.scout, first.scout)
        self.assertEqual(redirected.scout_zone, "B Entry")
        self.assertEqual(dict(redirected.teammates)["A1"], "Mid")

    def test_scout_stops_at_entry_and_leaves_site_choice_open(self):
        game = start_map_round(FRESH_LAYOUTS[0], 7, 22, "Mid", 7)
        starting_time = game.observe().time_left
        obs = advance(game, Call.SCOUT_A)
        self.assertEqual(obs.visible_sites, ("A Site",))
        self.assertEqual({zone for _, zone in obs.teammates if zone}, {"A Entry"})
        self.assertLess(obs.time_left, starting_time)
        self.assertIsNone(game.planted_at)
        self.assertIsNone(game.winner)
        advance(game, Call.B)
        self.assertIsNotNone(game.winner)

    def test_scout_respects_round_deadline(self):
        game = start_map_round(FRESH_LAYOUTS[0], 7, 1, "Attack Spawn", 7)
        obs = advance(game, Call.SCOUT_B)
        self.assertEqual(game.reason, "round clock expired")
        self.assertEqual(obs.visible_sites, ())

    def test_broad_curriculum_excludes_all_three_evaluation_layout_sets(self):
        seen = {tuple(sorted(layout.zones)) for layout in BROAD_LAYOUTS}
        held_out = GENERALIZATION_LAYOUTS + RESERVED_LAYOUTS + FRESH_LAYOUTS
        self.assertTrue(seen.isdisjoint(tuple(sorted(layout.zones)) for layout in held_out))

    def test_site_selection_holdouts_can_start_with_identical_information(self):
        observations = [
            start_map_round(layout, 7, 15, "Mid", 7).observe()
            for layout in RESERVED_LAYOUTS + FRESH_LAYOUTS
        ]
        self.assertTrue(all(obs == observations[0] for obs in observations))

    def test_travel_caller_uses_spike_carriers_route(self):
        for zone, call in (("A Entry", Call.A), ("B Entry", Call.B)):
            game = start_map_round(FRESH_LAYOUTS[0], 7, 18, zone, 5)
            self.assertEqual(travel_caller(game.observe(), False), call)

    def test_map_features_treat_a_and_b_visibility_alike(self):
        games = (
            start_map_round(TRAIN_LAYOUTS[0], 7, 18, "A Entry", 6),
            start_map_round(TRAIN_LAYOUTS[1], 7, 18, "B Entry", 6),
        )
        for index, game in enumerate(games):
            start = site_features(game.observe())
            after = site_features(advance(game, Call.HOLD))
            site_offset = 3 + index * 12
            other_offset = 3 + (1 - index) * 12
            self.assertEqual(start[site_offset + 4:site_offset + 7], (1.0, 0.0, 1.0))
            self.assertEqual(after[site_offset + 4:site_offset + 7], (1.0, 1.0, 0.0))
            self.assertEqual(after[other_offset + 4:other_offset + 7], (0.0, 0.0, 0.0))

    def test_map_training_layouts_exclude_both_test_suites(self):
        layouts = {tuple(sorted(layout.zones)) for layout in TRAIN_LAYOUTS}
        held_out = {tuple(sorted(layout.zones)) for layout in GENERALIZATION_LAYOUTS + RESERVED_LAYOUTS}
        self.assertTrue(layouts.isdisjoint(held_out))

    def test_generalization_distinguishes_empty_site_from_no_view(self):
        layout = GENERALIZATION_LAYOUTS[3]
        a_entry = layout.start(7, 18, 3, entry="A Entry")
        west = layout.start(7, 18, 3, entry="West")
        b_entry = layout.start(7, 18, 3, entry="B Entry")
        self.assertEqual(evidence(advance(a_entry, Call.HOLD)), (0, -1))
        self.assertEqual(evidence(advance(west, Call.HOLD)), (-1, -1))
        self.assertEqual(evidence(advance(b_entry, Call.HOLD)), (-1, 4))

    def test_entropy_bonus_keeps_alternatives_in_play(self):
        inputs = (1.0,) + (0.0,) * (FEATURE_COUNT - 1)
        policy = Policy([[1.0] + [0.0] * (FEATURE_COUNT - 1)] + [
            [0.0] * FEATURE_COUNT for _ in range(2)
        ], [0.0] * FEATURE_COUNT)
        transition = Transition(inputs, 0, 1 / 3, 0, 0, True)
        old = policy.probabilities(inputs)
        optimize(policy, [transition], Random(7), entropy_bonus=0.03)
        new = policy.probabilities(inputs)
        self.assertLess(new[0], old[0])
        self.assertGreater(new[1], old[1])

    def test_scouting_sweep_reports_behavior_separately_from_wins(self):
        fixed = score(clock_only, 73_000_000, 30)
        scout = score(strong_scouting_script, 73_000_000, 30)
        self.assertEqual(fixed.early_wait, 0)
        self.assertGreater(scout.early, 0)
        self.assertEqual(scout.early_wait, scout.early)
        self.assertEqual(scout.late_wait, 0)
        self.assertEqual(scout.correct_after_wait, scout.early_wait)

    def test_stronger_scouting_layouts_reveal_two_different_calls(self):
        games = [layout.start(7, 17, 3) for layout in STRONG_LAYOUTS]
        self.assertTrue(all(game.observe() == games[0].observe() for game in games))
        for game, expected in zip(games, (Call.A, Call.B, Call.A, Call.B)):
            self.assertEqual(strong_scouting_script(game.observe(), False), Call.HOLD)
            obs = advance(game, Call.HOLD)
            self.assertIn("A Site", obs.visible_sites)
            self.assertEqual(strong_scouting_script(obs, True), expected)

    def test_diagnostic_curriculum_only_reveals_sightings_in_warmup(self):
        for seed in range(20):
            training = diagnostic_episode(seed, "train").observe()
            evaluation = diagnostic_episode(seed, "eval").observe()
            self.assertIn(training.time_left, (4, 17, 18, 20, 21))
            self.assertIn(evaluation.time_left, (4, 16, 19))
            self.assertTrue(all(evaluation.tick - s.tick in (5, 7) for s in evaluation.last_seen))
            self.assertEqual(evaluation.visible_sites, ())
        warm = revealed_episode(7, "train").observe()
        self.assertIn("A Site", warm.visible_sites)
        self.assertFalse(any(s.tick == warm.tick for s in warm.last_seen))

    def test_diagnostic_scouting_script_changes_call_after_sighting(self):
        a_stack, balanced = [layout.start(7, 16, 3) for layout in LAYOUTS[:2]]
        for game, expected in ((a_stack, Call.A), (balanced, Call.B)):
            self.assertEqual(scouting_script(game.observe(), False), Call.HOLD)
            self.assertEqual(scouting_script(advance(game, Call.HOLD), True), expected)
        late = LAYOUTS[1].start(7, 4, 3)
        self.assertEqual(scouting_script(late.observe(), False), Call.A)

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
