"""Compare calls from an original synthetic 3D round state."""

import argparse
import json
from dataclasses import asdict, dataclass
from functools import cache
from math import exp, fsum, lgamma, log
from pathlib import Path
from random import Random

from arena import Arena
from map_curriculum import FRESH_LAYOUTS, RESERVED_LAYOUTS, start_map_round
from review_scenario import PRIORS, AnnotatedCase, load_case, sample_layout
from scenarios import committed_caller, travel_ticks
from tactiq import (
    PLANT_TICKS, SITE_ENTRIES, SOLO_SITES, SITES,
    Call, Frame, Observation, Round, approach_avoid, display, next_hop, play_round,
)


@dataclass(frozen=True)
class ReviewCase:
    start_zone: str
    time_left: int

    def start(self, seed: int, arena: Arena, prior: str = "uniform") -> Round:
        rng = Random(seed)
        layouts = RESERVED_LAYOUTS + FRESH_LAYOUTS
        zones = sample_layout(tuple(layout.zones for layout in layouts), rng, prior)
        layout = next(item for item in layouts if item.zones == zones)
        game = start_map_round(layout, rng.getrandbits(64), self.time_left, self.start_zone, 7)
        game.arena = arena
        return game


CASES = {
    "mid": ReviewCase("Mid", 22),
    "entry": ReviewCase("A Entry", 14),
    "late": ReviewCase("Mid", 8),
}
BRANCHES = {
    "commit-a": Call.A,
    "commit-b": Call.B,
    "hold": Call.HOLD,
    "scout-a": Call.SOLO_A,
    "scout-b": Call.SOLO_B,
}


@cache
def approach_zones(origin: str, site: str) -> frozenset[str]:
    zones = set()
    zone = origin
    while zone != site:
        zones.add(zone)
        zone, _ = next_hop(zone, site, approach_avoid(site))
    return frozenset(zones)


def choose_from_sightings(obs: Observation) -> Call:
    carrier = next((zone for name, zone in obs.teammates if obs.spike == f"carried by {name}"), None)
    if carrier is None:
        return Call.A
    distances = [travel_ticks(carrier, site) for site in SITES]
    scores = []
    for site, distance in zip(SITES, distances):
        visible = sum(s.zone == site and s.tick == obs.tick for s in obs.last_seen)
        estimated = visible if site in obs.visible_sites else 2
        route = approach_zones(carrier, site)
        route_contacts = sum(
            s.zone in route and obs.tick - s.tick <= 1 for s in obs.last_seen
        )
        too_late = max(0, distance + PLANT_TICKS - 1 - obs.time_left)
        scores.append((too_late, distance + 2 * (estimated + route_contacts)))
    return Call.A if scores[0] <= scores[1] else Call.B


def review_wait_caller(obs: Observation, waited: bool) -> Call:
    return choose_from_sightings(obs) if waited or obs.time_left <= 1 else Call.HOLD


def review(game: Round, action: Call) -> list[Frame]:
    frames = [game.frame()]
    if action == Call.HOLD and game.winner is None:
        frames.append(game.step(action))
    if action in SOLO_SITES:
        entry = SITE_ENTRIES[SOLO_SITES[action]]
        while game.winner is None:
            step = game.step(action)
            frames.append(step)
            obs = step.attackers
            active_zone = dict(obs.teammates).get(obs.scout)
            if active_zone in (None, entry) or obs.scout_reports:
                break
    if game.winner is None:
        commit = action if action in (Call.A, Call.B) else choose_from_sightings(game.observe())
        frames.extend(play_round(game, committed_caller(commit))[1:])
    return frames


def replay_record(frames: list[Frame], view: str) -> list[dict]:
    records = []
    for frame in frames:
        record = {
            "observation": asdict(frame.attackers),
            "order": frame.call.value if frame.call else None,
            "positions": dict(frame.visible_positions(view)),
            "winner": frame.winner,
            "reason": frame.reason,
        }
        if frame.geometry is not None:
            record["smoke_site"] = frame.geometry.smoke_site
            if view == "spectator":
                record["contacts"] = frame.geometry.contacts
                record["events"] = frame.events
        records.append(record)
    return records


@dataclass
class Result:
    wins: int = 0
    plants: int = 0
    timeouts: int = 0
    won_only: int = 0
    lost_only: int = 0


def paired_p_value(gained: int, lost: int) -> float:
    """Exact two-sided sign test on seeds with different win outcomes."""
    n = gained + lost
    end = min(gained, lost)
    if end * 2 == n:
        return 1.0
    largest = lgamma(n + 1) - lgamma(end + 1) - lgamma(n - end + 1) - n * log(2)
    mass = exp(largest)
    probabilities = [mass]
    for k in range(end, 0, -1):
        mass *= k / (n - k + 1)
        probabilities.append(mass)
    return min(1.0, 2 * fsum(probabilities))


def compare(
    case: ReviewCase | AnnotatedCase, arena: Arena, seed: int, rounds: int,
    prior: str = "uniform", reference: str = "commit-a",
) -> dict[str, Result]:
    results = {name: Result() for name in BRANCHES}
    call_order = (reference, *(name for name in BRANCHES if name != reference))
    for run_seed in range(seed, seed + rounds):
        baseline_win = False
        for name in call_order:
            outcome = results[name]
            frame = review(case.start(run_seed, arena, prior), BRANCHES[name])[-1]
            won = frame.winner == "Attackers"
            if name == reference:
                baseline_win = won
            outcome.wins += won
            outcome.plants += frame.attackers.spike_ticks_left is not None
            outcome.timeouts += frame.reason == "round clock expired"
            outcome.won_only += won and not baseline_win
            outcome.lost_only += baseline_win and not won
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=CASES, default="mid")
    parser.add_argument("--scenario-file", type=Path, help="load a public starting state from JSON")
    parser.add_argument("--seed", type=int, default=9000)
    parser.add_argument("--rounds", type=int, default=200)
    parser.add_argument("--prior", choices=PRIORS, default="uniform", help="assumption about unobserved defenders")
    parser.add_argument("--reference", choices=BRANCHES, help="call used for paired win comparisons")
    parser.add_argument("--sensitivity", action="store_true", help="compare call rankings across all hidden-position priors")
    parser.add_argument("--replay", choices=BRANCHES)
    parser.add_argument("--view", choices=("attackers", "spectator"), default="attackers")
    parser.add_argument("--window", action="store_true", help="open the selected branch in the 3D viewer")
    parser.add_argument("--interactive", action="store_true", help="open the interactive round-review demo")
    parser.add_argument("--practice", action="store_true", help="choose a call before seeing synthetic results")
    parser.add_argument("--playtest", action="store_true", help="run practice and collect local before-and-after responses")
    parser.add_argument("--json", action="store_true", help="print the comparison or selected replay as JSON")
    parser.add_argument("--contact-rate", type=float, default=0.25)
    parser.add_argument("--holding-bonus", type=float, default=0.10)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if (args.practice or args.playtest) and (args.interactive or args.window or args.replay or args.json or args.sensitivity or args.scenario_file):
        parser.error("--practice opens the three built-in exercises in its own window")
    if args.window and not args.replay:
        parser.error("--window requires --replay")
    if args.json and (args.window or args.interactive):
        parser.error("--json requires command-line output")
    if args.sensitivity and (args.replay or args.interactive):
        parser.error("--sensitivity compares batches and requires command-line output")
    try:
        arena = Arena(contact_probability=args.contact_rate, holding_advantage=args.holding_bonus)
    except ValueError as error:
        parser.error(str(error))
    if args.practice or args.playtest:
        from practice_view import show_practice

        show_practice(args.seed, args.rounds, arena, args.playtest)
        return
    cases, case_name = CASES, args.case
    if args.scenario_file:
        try:
            imported = load_case(args.scenario_file)
        except (OSError, UnicodeError, ValueError) as error:
            parser.error(f"scenario file: {error}")
        case_name = imported.title
        cases = {**CASES, case_name: imported}
    if args.interactive:
        from review_view import show_review

        show_review(case_name, args.seed, args.rounds, args.view, cases, args.prior, arena)
        return
    case = cases[case_name]
    encounter = {"contact_rate": arena.contact_probability, "holding_bonus": arena.holding_advantage}
    recorded = case.recorded_call if isinstance(case, AnnotatedCase) else None
    reference = args.reference or recorded or "commit-a"
    if args.replay:
        frames = review(case.start(args.seed, arena, args.prior), BRANCHES[args.replay])
        if args.window:
            from arena_view import show

            show(frames, args.view)
        elif args.json:
            print(json.dumps({
                "case": case_name, "seed": args.seed, "prior": args.prior,
                "view": args.view, "branch": args.replay, "encounter": encounter,
                "frames": replay_record(frames, args.view),
            }, indent=2))
        else:
            for frame in frames:
                display(frame, args.view)
        return

    if args.sensitivity:
        profiles = {prior: compare(case, arena, args.seed, args.rounds, prior, reference) for prior in PRIORS}
        if args.json:
            print(json.dumps({
                "case": case_name, "seed": args.seed, "rounds_per_call": args.rounds,
                "reference": reference, "encounter": encounter,
                "priors": {
                    prior: {name: asdict(outcome) for name, outcome in results.items()}
                    for prior, results in profiles.items()
                },
            }, indent=2))
        else:
            print(f"{case_name} | {args.rounds} synthetic rounds per call and prior")
            print(f"{'Call':<12}" + "".join(f"{prior:>12}" for prior in PRIORS))
            for name in BRANCHES:
                rates = (results[name].wins / args.rounds for results in profiles.values())
                print(f"{name:<12}" + "".join(f"{rate:>12.1%}" for rate in rates))
        return
    results = compare(case, arena, args.seed, args.rounds, args.prior, reference)
    if args.json:
        print(json.dumps({
            "case": case_name, "seed": args.seed, "rounds_per_call": args.rounds, "reference": reference,
            "prior": args.prior,
            "encounter": encounter,
            "recorded_outcome": case.recorded_outcome if isinstance(case, AnnotatedCase) else None,
            "results": {name: asdict(outcome) for name, outcome in results.items()},
        }, indent=2))
        return
    print(f"{case.start_zone} | {case.time_left} ticks left | {args.rounds} synthetic rounds per call | {args.prior}")
    print(f"Paired reference {reference}")
    if isinstance(case, AnnotatedCase) and case.recorded_outcome is not None:
        print(f"Recorded outcome {case.recorded_outcome}")
    print(f"{'Call':<12} {'Win rate':>9} {'Plants':>8} {'Timeouts':>9} {'Wins gained/lost':>18}")
    for name, result in results.items():
        print(
            f"{name:<12} {result.wins / args.rounds:>9.1%} {result.plants:>8} "
            f"{result.timeouts:>9} {result.won_only:>12}/{result.lost_only:<9}"
        )


if __name__ == "__main__":
    main()
