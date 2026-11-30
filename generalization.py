"""Evaluate scouting policies on held-out starting zones and defender layouts."""

import argparse
import json
from collections import Counter
from itertools import product
from pathlib import Path

from diagnostic_curriculum import strong_episode, strong_revealed_episode
from map_curriculum import FRESH_LAYOUTS, RESERVED_LAYOUTS, start_map_round, travel_caller
from tactiq import Call, Observation, SITES
from train_local import Policy, train
from training_cases import advance
from wait_diagnostic import Layout, finish

ENTRIES = ("A Entry", "West", "Courtyard", "B Entry")
CLOCKS = (5, 18)
CALLS = (Call.A, Call.B)
LAYOUTS = (
    Layout("Three A two B", ("A Site",) * 3 + ("B Site",) * 2),
    Layout("Two A three B", ("A Site",) * 2 + ("B Site",) * 3),
    Layout("Three A two Mid", ("A Site",) * 3 + ("Mid",) * 2),
    Layout("Four B one Mid", ("B Site",) * 4 + ("Mid",)),
)


def evidence(obs: Observation) -> tuple[int, ...]:
    return tuple(
        sum(s.zone == site and s.tick == obs.tick for s in obs.last_seen)
        if site in obs.visible_sites else -1
        for site in SITES
    )


def start_case(layout: Layout, seed: int, clock: int, entry: str, reserved: bool):
    if reserved:
        return start_map_round(layout, seed, clock, entry, 7)
    return layout.start(seed, clock, 3, entry=entry)


def calibrate(entry: str, clock: int, seeds: range, layouts: tuple[Layout, ...], use_nearest_sighting: bool):
    fixed = Counter()
    branch = Counter()
    for seed, layout, call in product(seeds, layouts, CALLS):
        game = start_case(layout, seed, clock, entry, use_nearest_sighting)
        fixed[call] += finish(game, call).win
        game = start_case(layout, seed, clock, entry, use_nearest_sighting)
        signal = evidence(advance(game, Call.HOLD))
        branch[signal, call] += finish(game, call).win
    default = max(CALLS, key=fixed.__getitem__)
    plan = {signal: max(CALLS, key=lambda call: branch[signal, call]) for signal, _ in branch}
    use_wait = sum(branch[signal, call] for signal, call in plan.items()) > fixed[default]
    return default, plan, use_wait


def compare(
    entry: str, clock: int, rounds: int, seed: int, model: Policy,
    reserved: bool = False, *, fresh: bool = False,
) -> Counter:
    layouts = FRESH_LAYOUTS if fresh else RESERVED_LAYOUTS if reserved else LAYOUTS
    nearest_sighting = reserved or fresh
    default, plan, use_wait = calibrate(entry, clock, range(seed, seed + rounds), layouts, nearest_sighting)
    tally = Counter()
    for test_seed, layout in product(range(seed + rounds, seed + 2 * rounds), layouts):
        game = start_case(layout, test_seed, clock, entry, nearest_sighting)
        travel_call = travel_caller(game.observe(), False)
        fixed_wins = finish(game, default).win
        tally["fixed"] += fixed_wins
        if travel_call == default:
            tally["travel"] += fixed_wins
        else:
            game = start_case(layout, test_seed, clock, entry, nearest_sighting)
            tally["travel"] += finish(game, travel_call).win
        game = start_case(layout, test_seed, clock, entry, nearest_sighting)
        if use_wait:
            signal = evidence(advance(game, Call.HOLD))
            tally["reference"] += finish(game, plan.get(signal, default)).win
        else:
            tally["reference"] += fixed_wins

        game = start_case(layout, test_seed, clock, entry, nearest_sighting)
        obs = game.observe()
        call = model.choose(obs, False)
        if call == Call.HOLD:
            tally["wait"] += 1
            obs = advance(game, call)
            tally["new_view"] += any(count >= 0 for count in evidence(obs))
            while game.winner is None and call == Call.HOLD:
                call = model.choose(obs, True)
                if call == Call.HOLD:
                    tally["repeat"] += 1
                obs = advance(game, call)
        else:
            advance(game, call)
        if call in CALLS:
            tally[call.value] += 1
        tally["ppo"] += game.winner == "Attackers"
    return tally


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=200, help="seeds per layout in each split")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--train-seed", type=int, default=7)
    parser.add_argument("--load", type=Path)
    suites = parser.add_mutually_exclusive_group()
    suites.add_argument("--reserved", action="store_true", help="use the reserved layouts and starts")
    suites.add_argument("--fresh", action="store_true", help="use the site-selection holdout")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.load:
        model = Policy(**json.loads(args.load.read_text(encoding="utf-8")))
    else:
        print(f"Training seed {args.train_seed} on the existing scouting curriculum", flush=True)
        model = train(60_000, args.train_seed, strong_episode, strong_revealed_episode, 0.03)
    entries, clocks, default_seed, layouts = ENTRIES, CLOCKS, 74_000_000, LAYOUTS
    if args.reserved:
        entries, clocks, default_seed, layouts = ("East", "Mid", "Attack Spawn"), (6, 15, 22), 75_000_000, RESERVED_LAYOUTS
    if args.fresh:
        entries, clocks, default_seed, layouts = ("Attack Spawn", "Mid", "West", "B Entry"), (8, 14, 21), 77_000_000, FRESH_LAYOUTS
    seed = args.seed if args.seed is not None else default_seed
    cases = args.rounds * len(layouts)
    print("Start         Clock   Fixed   Reference  Shortest    PPO    PPO waits   Sites in view   Extra waits    A     B")
    overall = Counter()
    for entry, clock in product(entries, clocks):
        row = compare(entry, clock, args.rounds, seed, model, args.reserved, fresh=args.fresh)
        print(
            f"{entry:<13} {clock:>4}  {row['fixed'] / cases:>6.1%}"
            f"    {row['reference'] / cases:>6.1%}    {row['travel'] / cases:>6.1%}    {row['ppo'] / cases:>6.1%}"
            f"    {row['wait']:>4}/{cases}     {row['new_view']:>4}/{row['wait']:<4}    {row['repeat']:>5}"
            f"    {row['A']:>4}  {row['B']:>4}",
            flush=True,
        )
        overall.update(row)
    total = cases * len(entries) * len(clocks)
    print(
        f"Overall on {total} rounds: fixed {overall['fixed'] / total:.1%}, "
        f"reference {overall['reference'] / total:.1%}, shortest {overall['travel'] / total:.1%}, "
        f"PPO {overall['ppo'] / total:.1%}."
    )


if __name__ == "__main__":
    main()
