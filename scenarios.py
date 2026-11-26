"""Benchmark scripted calls on synthetic mid-round decisions."""

import argparse
from dataclasses import dataclass
from functools import cache
from random import Random

from tactiq import (
    PLANT_TICKS, ROUND_TICKS, Call, Caller, Frame, Observation, Round, Sighting, approach_avoid, display,
    next_hop, play_round,
)


@dataclass(frozen=True)
class Scenario:
    time_left: int
    sighting_age: int
    setups: tuple[str, ...]
    entry: str = "A Entry"

    def start(self, seed: int) -> Round:
        setup = Random(seed).choice(self.setups)
        game = Round(seed, setup)
        game.tick = ROUND_TICKS - self.time_left
        for player in game.attackers:
            player.zone = self.entry
        for defender in game.defenders[:3]:
            game.last_seen[defender.name] = Sighting(
                defender.name, "A Site", game.tick - self.sighting_age
            )
        return game


SCENARIOS = {
    "early-stack": Scenario(24, 0, ("a-heavy",)),
    "late-stack": Scenario(5, 0, ("a-heavy",)),
    "stale-sighting": Scenario(18, 6, ("a-heavy", "b-heavy")),
}
STRATEGIES = ("commit", "rotate", "clock-aware")


@cache
def travel_ticks(source: str, target: str) -> int:
    ticks = 0
    while source != target:
        source, duration = next_hop(source, target, approach_avoid(target))
        ticks += duration
    return ticks


def first_call(strategy: str, obs: Observation) -> Call:
    if strategy == "commit":
        return Call.A
    if strategy == "rotate":
        return Call.B
    carrier_zone = next((zone for name, zone in obs.teammates if obs.spike == f"carried by {name}"), None)
    if carrier_zone is None:
        return Call.A
    plant_budget = travel_ticks(carrier_zone, "B Site") + PLANT_TICKS - 1
    if obs.time_left < plant_budget:
        return Call.A
    recent = tuple(s for s in obs.last_seen if obs.tick - s.tick <= 1)
    if not recent and obs.time_left > plant_budget:
        return Call.HOLD
    return Call.B if sum(s.zone == "A Site" for s in recent) >= 3 else Call.A


def run_scenario(scenario: Scenario, strategy: str, seed: int) -> list[Frame]:
    game = scenario.start(seed)
    decision = first_call(strategy, game.observe())
    start = game.frame()
    held = None
    if decision == Call.HOLD:
        held = game.step(Call.HOLD)
        decision = first_call(strategy, game.observe())

    played = play_round(game, committed_caller(decision))
    return [start, held, *played[1:]] if held is not None else played


def committed_caller(decision: Call) -> Caller:
    site = "B" if decision == Call.B else "A"
    normal, smoke = (Call.B, Call.SMOKE_B) if site == "B" else (Call.A, Call.SMOKE_A)

    def caller(obs: Observation) -> Call:
        if obs.smoke_charges and obs.spike_ticks_left is None:
            if any(zone in (f"{site} Entry", f"{site} Site") for _, zone in obs.teammates):
                return smoke
        return normal

    return caller


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--scenario", choices=SCENARIOS)
    parser.add_argument("--replay", choices=STRATEGIES)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.replay:
        if not args.scenario:
            parser.error("--replay requires --scenario")
        for frame in run_scenario(SCENARIOS[args.scenario], args.replay, args.seed):
            display(frame, "attackers")
        return

    selected = (args.scenario,) if args.scenario else SCENARIOS
    totals = dict.fromkeys(STRATEGIES, 0)
    print(f"Rounds per caller and scenario: {args.rounds} | first seed: {args.seed}")
    print(f"{'Scenario':<18} {'Caller':<12} {'Attacker wins':>14} {'Plants':>8}")
    for name in selected:
        for strategy in STRATEGIES:
            wins = plants = 0
            for seed in range(args.seed, args.seed + args.rounds):
                final = run_scenario(SCENARIOS[name], strategy, seed)[-1]
                wins += final.winner == "Attackers"
                plants += final.attackers.spike_ticks_left is not None
            print(f"{name:<18} {strategy:<12} {wins / args.rounds:>14.1%} {plants / args.rounds:>8.1%}")
            totals[strategy] += wins
    if not args.scenario:
        for strategy, wins in totals.items():
            print(f"{'Overall':<18} {strategy:<12} {wins / (args.rounds * len(SCENARIOS)):>14.1%}")


if __name__ == "__main__":
    main()
