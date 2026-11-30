import unittest
from dataclasses import replace
from pathlib import Path

from arena import Arena, POSITIONS, WALLS
from first_call_fit import CALLS, fit
from graybox import Box, eyes
from round_review import (
    BRANCHES, CASES, approach_zones, choose_from_sightings, compare, replay_record, review,
)
from review_scenario import PRIORS, load_case, parse_case
from simulation_audit import audit_full_rounds, paired_p_value, verify_replay
from probe_costs import trial
from map_curriculum import FRESH_LAYOUTS
from map_curriculum import site_features
from tactiq import EDGES, ROUND_TICKS, SPIKE_TICKS, Call, Player, Round, Sighting, play, scripted_caller


def lane_round(arena: Arena) -> Round:
    game = Round(7, "balanced", arena)
    for player in game.attackers[1:] + game.defenders[1:]:
        player.alive = False
    game.attackers[0].zone = "A Entry"
    game.defenders[0].zone = "A Site"
    return game


class ArenaTests(unittest.TestCase):
    def test_checked_sites_preserve_known_count_and_empty_sites_under_all_priors(self):
        payload = {
            "time_left": 15, "attackers": {"A1": "B Entry"}, "spike_carrier": "A1",
            "defenders_alive": 2,
            "last_seen": [{"player": "D5", "zone": "B Site", "age_ticks": 0}],
        }
        for prior in PRIORS:
            for seed in range(20):
                occupied = parse_case(payload).start(seed, Arena(), prior)
                self.assertEqual(
                    [p.name for p in occupied.defenders if p.alive and p.zone == "B Site"],
                    ["D5"],
                )
                empty = parse_case({**payload, "last_seen": [], "checked_sites": ["B Site"]}).start(
                    seed, Arena(), prior,
                )
                self.assertIn("B Site", empty.observe().visible_sites)
                self.assertFalse(any(p.alive and p.zone == "B Site" for p in empty.defenders))

    def test_audit_checks_pairing_and_rejects_frames_after_round_end(self):
        self.assertAlmostEqual(paired_p_value(8, 0), 2 / 256)
        self.assertEqual(paired_p_value(5, 5), 1.0)
        self.assertEqual(sum(audit_full_rounds(2, 101_000_000).values()), 18)
        frames = play(101_000_000, "balanced", scripted_caller("A"), Arena())
        with self.assertRaisesRegex(ValueError, "frames after round end"):
            verify_replay(frames + frames[-1:])

    def test_example_files_run_every_branch(self):
        for path in sorted(Path(__file__).with_name("examples").glob("*.json")):
            with self.subTest(path=path.name):
                case = load_case(path)
                result = compare(case, Arena(), 9010, 2, reference=case.recorded_call)
                self.assertEqual(set(result), set(BRANCHES))

    def test_holding_bonus_favors_stationary_token_with_matched_draws(self):
        from random import Random

        arena = Arena(contact_probability=1.0, holding_advantage=0.1)
        standing, moving = Random(1), Random(1)
        results = [
            (arena.contest(standing, False, True), arena.contest(moving, True, False))
            for _ in range(100)
        ]
        self.assertIn(("defender", "attacker"), results)
        self.assertNotIn(("attacker", "defender"), results)
        with self.assertRaises(ValueError):
            Arena(contact_probability=1.1)

    def test_geometry_observation_reports_own_position_between_nodes(self):
        game = Round(7, "balanced", Arena(contact_probability=0))
        frame = game.step(Call.A)
        actual = dict(frame.attackers.teammate_points)
        self.assertNotEqual(actual["A1"], POSITIONS["Attack Spawn"])
        self.assertEqual(dict(frame.attackers.teammates)["A1"], "Attack Spawn")
        self.assertTrue(all(name.startswith("A") for name in actual))

    def test_attacker_json_replay_does_not_publish_unseen_positions(self):
        frames = review(CASES["mid"].start(9000, Arena()), Call.A)
        attacker = replay_record(frames, "attackers")
        spectator = replay_record(frames, "spectator")
        self.assertTrue(all(name.startswith("A") for name in attacker[0]["positions"]))
        self.assertTrue(any(name.startswith("D") for name in spectator[0]["positions"]))
        self.assertFalse(any("events" in frame or "contacts" in frame for frame in attacker))

    def test_first_call_fit_ranks_paired_winning_branch_highest(self):
        obs = CASES["mid"].start(9000, Arena()).observe()
        inputs = site_features(obs)
        model = fit([(inputs, tuple(call == Call.HOLD for call in CALLS))] * 8, 7)
        self.assertEqual(model.choose(obs), Call.HOLD)

    def test_route_contact_can_change_post_scout_call_before_arrival(self):
        obs = CASES["mid"].start(9000, Arena()).observe()
        initial = choose_from_sightings(obs)
        a_route = approach_zones("Mid", "A Site")
        b_route = approach_zones("Mid", "B Site")
        self.assertNotEqual(a_route, b_route)
        route = a_route - b_route if initial == Call.A else b_route - a_route
        zone = min(route)
        reports = tuple(Sighting(f"D{i}", zone, obs.tick) for i in range(1, 5))
        self.assertNotEqual(choose_from_sightings(replace(obs, last_seen=reports)), initial)
        stale = tuple(replace(report, tick=obs.tick - 3) for report in reports)
        self.assertEqual(choose_from_sightings(replace(obs, last_seen=stale)), initial)

    def test_review_uses_same_start_and_reaches_an_outcome_for_every_call(self):
        case, arena = CASES["mid"], Arena()
        starts = []
        for action in BRANCHES.values():
            frames = review(case.start(9000, arena), action)
            starts.append(frames[0])
            self.assertIsNotNone(frames[-1].winner)
        self.assertTrue(all(frame == starts[0] for frame in starts))
        results = compare(case, arena, 9000, 5)
        self.assertEqual(results, compare(case, arena, 9000, 5))
        fixed = results["commit-a"].wins
        for result in results.values():
            self.assertEqual(result.wins - fixed, result.won_only - result.lost_only)
        alternate = compare(case, arena, 9000, 5, reference="scout-b")
        self.assertEqual(alternate["scout-b"].won_only, 0)
        self.assertEqual(alternate["scout-b"].lost_only, 0)
        self.assertEqual([r.wins for r in results.values()], [r.wins for r in alternate.values()])

    def test_imported_scenario_samples_hidden_state_without_changing_observation(self):
        path = Path(__file__).with_name("examples") / "mid_round.json"
        case = load_case(path)
        samples = [case.start(seed, Arena()) for seed in range(8)]
        self.assertEqual({game.observe() for game in samples}, {samples[0].observe()})
        self.assertGreater(len({game.frame().defenders for game in samples}), 1)
        self.assertTrue(all(sum(p.alive for p in game.defenders) == 4 for game in samples))
        self.assertEqual(dict(samples[0].observe().teammates)["A3"], "West")
        for prior in PRIORS:
            self.assertTrue(all(case.start(seed, Arena(), prior).observe() == samples[0].observe()
                                for seed in range(8)))

    def test_import_preserves_confirmed_contact_and_rejects_invalid_carrier(self):
        payload = {
            "time_left": 15, "attackers": {"A1": "A Entry"},
            "spike_carrier": "A1", "defenders_alive": 2,
            "last_seen": [{"player": "D5", "zone": "A Site", "age_ticks": 0}],
        }
        case = parse_case(payload)
        annotated = parse_case({**payload, "recorded_call": "scout-a", "recorded_outcome": "loss"})
        self.assertEqual(annotated.recorded_outcome, "loss")
        for seed in range(8):
            game = case.start(seed, Arena())
            self.assertEqual(game.frame(), annotated.start(seed, Arena()).frame())
            self.assertEqual(dict(game.frame().defenders)["D5"], "A Site")
            self.assertEqual(game.observe().visible_sites, ("A Site",))
        with self.assertRaisesRegex(ValueError, "active attacker"):
            parse_case({**payload, "spike_carrier": "A2"})

    def test_offline_control_keeps_identical_outcomes_when_removals_already_disabled(self):
        arena = Arena(contact_probability=0)
        result = trial(FRESH_LAYOUTS[0], 7, "Mid", 22, Call.SPLIT_A, Call.B, arena, True)
        self.assertEqual(result.scout, result.protected)

    def test_3d_hold_preserves_in_transit_position_and_redirect_backtracks(self):
        player = Player("A1", "West")
        player.move_in_geometry("Mid", ())
        player.move_in_geometry("Mid", ())
        position = Round.point(player)
        player.move_in_geometry("West", (), hold=True)
        self.assertEqual(position, Round.point(player))
        player.move_in_geometry("A Entry", ())
        self.assertEqual(player.zone, "West")
        self.assertEqual(player.next_zone, "Mid")
        self.assertEqual(player.progress, 1)
        player.move_in_geometry("A Entry", ())
        self.assertEqual(Round.point(player), POSITIONS["West"])
        player.move_in_geometry("A Entry", ())
        self.assertEqual(player.next_zone, "A Entry")

    def test_original_movement_edges_do_not_cross_walls(self):
        for left, right, _ in EDGES:
            for height in (lambda p: p, eyes):
                with self.subTest(edge=(left, right), height=height):
                    self.assertFalse(any(
                        wall.blocks(height(POSITIONS[left]), height(POSITIONS[right])) for wall in WALLS
                    ))

    def test_clear_cross_zone_contact_can_eliminate_a_token(self):
        frame = lane_round(Arena(walls=(), contact_probability=1.0)).step(Call.HOLD)
        self.assertEqual(frame.geometry.contacts, (("A1", "D1"),))
        self.assertTrue(any("A Entry and A Site" in event for event in frame.events))
        self.assertEqual(frame.attackers.last_seen[0].player, "D1")

    def test_visible_players_can_both_remain_after_a_tick(self):
        frame = lane_round(Arena(walls=(), contact_probability=0.0)).step(Call.HOLD)
        self.assertEqual(frame.geometry.contacts, (("A1", "D1"),))
        self.assertEqual(len(frame.geometry.positions), 2)
        self.assertIsNone(frame.winner)

    def test_wall_and_smoke_prevent_contact(self):
        wall = Box((-10, 3, 0), (-7, 4, 4))
        game = lane_round(Arena(walls=(wall,), contact_probability=1.0))
        frame = game.step(Call.HOLD)
        self.assertFalse(frame.geometry.contacts)
        self.assertFalse(frame.attackers.last_seen)
        game = lane_round(Arena(walls=(), contact_probability=1.0))
        game.smoked_zone, game.smoke_until = "A Site", 5
        frame = game.step(Call.HOLD)
        self.assertFalse(frame.geometry.contacts)
        self.assertIsNone(frame.winner)
        for _ in range(4):
            frame = game.step(Call.HOLD)
        self.assertEqual(frame.geometry.contacts, (("A1", "D1"),))

    def test_geometry_round_replays_and_terminates(self):
        arena = Arena()
        for seed in range(10):
            a = play(seed, "balanced", scripted_caller("reactive"), arena)
            b = play(seed, "balanced", scripted_caller("reactive"), arena)
            self.assertEqual(a, b)
            self.assertLessEqual(a[-1].attackers.tick, ROUND_TICKS + SPIKE_TICKS)
            self.assertIsNotNone(a[-1].winner)


if __name__ == "__main__":
    unittest.main()
