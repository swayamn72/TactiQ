"""Compare simulated site-entry scouting against immediate site calls."""

import argparse
from collections import Counter
from dataclasses import dataclass
from itertools import product

from generalization import evidence
from map_curriculum import FRESH_LAYOUTS, RESERVED_LAYOUTS, start_map_round
from tactiq import (
    SCOUT_SITES, SITE_ENTRIES, SOLO_ORDERS, SOLO_SITES, SPLIT_FALLBACKS,
    SITES, Call, Observation, Round,
)
from training_cases import advance
from wait_diagnostic import Layout, Outcome, finish

COMMITS = (Call.A, Call.B)
LAYOUTS = RESERVED_LAYOUTS + FRESH_LAYOUTS
Signal = tuple[tuple[int, ...], tuple[tuple[str, int], ...]]


@dataclass(frozen=True)
class Probe:
    signal: tuple[Signal, Signal]
    ticks: int
    outcomes: dict[Call, Outcome]
    early_report: bool
    lost_scout: bool
    fallback_signal: Signal


def fallback_signal(obs: Observation) -> Signal:
    zones = {zone for name, zone in obs.teammates if name != obs.scout and zone is not None}
    visible = {site for site, entry in SITE_ENTRIES.items() if entry in zones or site in zones}
    contacts = Counter(
        sighting.zone for sighting in obs.last_seen
        if sighting.tick == obs.tick and (sighting.zone in zones or sighting.zone in visible)
    )
    return tuple(contacts[site] if site in visible else -1 for site in SITES), tuple(sorted(contacts.items()))


def scout_until_report(game: Round, order: Call, origin: str) -> tuple[Observation, bool, bool]:
    entry = SITE_ENTRIES[SOLO_SITES[order]]
    while True:
        obs = advance(game, order)
        position = dict(obs.teammates).get(obs.scout)
        lost_scout = obs.scout is not None and position is None
        early = bool(obs.scout_reports) and obs.scout_zone not in (origin, entry)
        if game.winner or position is None or position == entry or early:
            return obs, early, lost_scout


def simulate(layout: Layout, seed: int, zone: str, clock: int, scout: Call) -> Probe:
    outcomes = {}
    early = lost_scout = False
    for commit in COMMITS:
        game = start_map_round(layout, seed, clock, zone, 7)
        if scout in SOLO_SITES:
            obs, early, lost_scout = scout_until_report(game, scout, zone)
        else:
            obs = advance(game, scout)
        outcomes[commit] = finish(game, commit)
    contacts = Counter(report.zone for report in obs.scout_reports)
    fallback = fallback_signal(obs)
    signal = fallback, (evidence(obs), tuple(sorted(contacts.items())))
    return Probe(signal, clock - obs.time_left, outcomes, early, lost_scout, fallback)


def samples(zone: str, clock: int, seeds: range, orders: tuple[Call, ...]):
    for seed, layout in product(seeds, LAYOUTS):
        immediate = {
            call: finish(start_map_round(layout, seed, clock, zone, 7), call)
            for call in COMMITS
        }
        probes = {scout: simulate(layout, seed, zone, clock, scout) for scout in orders}
        yield immediate, probes


def calibrate(zone: str, clock: int, seeds: range, orders: tuple[Call, ...]):
    fixed = Counter()
    blind = {scout: Counter() for scout in orders}
    by_signal = {scout: {} for scout in orders}
    by_fallback = {scout: {} for scout in orders}
    for immediate, probes in samples(zone, clock, seeds, orders):
        for call in COMMITS:
            fixed[call] += immediate[call].win
        for scout, attempt in probes.items():
            counts = by_signal[scout].setdefault(attempt.signal, Counter())
            fallback = by_fallback[scout].setdefault(attempt.fallback_signal, Counter())
            for call in COMMITS:
                blind[scout][call] += attempt.outcomes[call].win
                counts[call] += attempt.outcomes[call].win
                fallback[call] += attempt.outcomes[call].win
    best_fixed = max(COMMITS, key=fixed.__getitem__)
    best_blind = {scout: max(COMMITS, key=counts.__getitem__) for scout, counts in blind.items()}
    plans, fallback_plans = (
        {
            scout: {signal: max(COMMITS, key=counts.__getitem__) for signal, counts in signals.items()}
            for scout, signals in cases.items()
        }
        for cases in (by_signal, by_fallback)
    )
    return best_fixed, best_blind, plans, fallback_plans


def report(zone: str, clock: int, seed: int, rounds: int, orders: tuple[Call, ...]) -> None:
    fixed, blind, plans, fallback_plans = calibrate(zone, clock, range(seed, seed + rounds), orders)
    scores = Counter()
    for immediate, probes in samples(zone, clock, range(seed + rounds, seed + 2 * rounds), orders):
        scores["fixed"] += immediate[fixed].win
        for scout, attempt in probes.items():
            call = plans[scout].get(attempt.signal, blind[scout])
            fallback_call = fallback_plans[scout].get(attempt.fallback_signal, blind[scout])
            after_scout = attempt.outcomes[call]
            scores[scout, "blind"] += attempt.outcomes[blind[scout]].win
            scores[scout, "fallback"] += attempt.outcomes[fallback_call].win
            scores[scout, "informed"] += after_scout.win
            scores[scout, "ticks"] += attempt.ticks
            scores[scout, "lost_plants"] += immediate[call].plant and after_scout.timeout
            scores[scout, "switch"] += call != blind[scout]
            scores[scout, "early"] += attempt.early_report
            scores[scout, "lost_scout"] += attempt.lost_scout
    n = len(LAYOUTS) * rounds
    for scout in orders:
        print(
            f"{zone:<13} {clock:>5}  {scout.value:<12} {scores['fixed'] / n:>6.1%} ({fixed.value})"
            f"  {scores[scout, 'blind'] / n:>6.1%}  {scores[scout, 'fallback'] / n:>8.1%}"
            f"  {scores[scout, 'informed'] / n:>8.1%}"
            f"  {scores[scout, 'ticks'] / n:>5.1f}  {scores[scout, 'switch']:>8}  "
            f"{scores[scout, 'lost_plants']:>11}  {scores[scout, 'early']:>5}  "
            f"{scores[scout, 'lost_scout']:>8}",
            flush=True,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=300, help="seeds per layout in each split")
    parser.add_argument("--seed", type=int, default=80_000_000)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--solo", action="store_true", help="scout with one teammate while the team holds")
    modes.add_argument("--split", action="store_true", help="move the team toward the other entry while scouting")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(f"{args.rounds * len(LAYOUTS)} evaluation rounds per row")
    orders = tuple(SPLIT_FALLBACKS if args.split else SOLO_ORDERS if args.solo else SCOUT_SITES)
    print("Start         Clock  Scout           Fixed     Blind  Fallback  Informed  Ticks  Changed  Timeout loss  Early  Scout out")
    for zone, clock in product(("Mid", "Attack Spawn"), (8, 15, 22)):
        report(zone, clock, args.seed, args.rounds, orders)


if __name__ == "__main__":
    main()
