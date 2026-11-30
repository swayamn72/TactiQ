"""Measure how much a first call could gain from observations and hidden layouts.

Every start is played under all five review calls with the same seed. Three
tabular callers are fit on calibration seeds and scored on separate
evaluation seeds:

- blind: one call for every start
- observed: the best call for each attacker-observation cell
- layout only: the best call for each hidden layout, ignoring observations
- layout oracle: the best call for each observation cell and hidden layout

Selecting on calibration seeds and scoring on fresh seeds avoids the
winner's-curse bias of picking the maximum of noisy rates on the same data,
but sparse cells make that estimate a lower bound on the value of layout
knowledge. The in-sample oracle, scored on its own calibration seeds, is
the matching upper bound. The per-seed hindsight bound is reported only as
an indication of how much outcome variance remains after the first call.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Callable

from arena import Arena
from map_curriculum import geometry_episode, site_features
from round_review import BRANCHES, review
from rules import RULES, arena_for
from tactiq import Call, Round

CALLS = tuple(BRANCHES.values())


@dataclass(frozen=True)
class Start:
    observed: tuple
    layout: tuple[str, ...]
    wins: tuple[bool, ...]


def observed_key(game: Round) -> tuple:
    """Everything the attacking caller can see, as the PPO features encode it."""
    return tuple(round(value, 6) for value in site_features(game.observe()))


def layout_key(game: Round) -> tuple[str, ...]:
    return tuple(sorted(player.zone for player in game.defenders if player.alive))


def episode(seed: int, split: str, arena: Arena) -> Round:
    game = geometry_episode(seed, split)
    game.arena = arena
    return game


def collect(first_seed: int, rounds: int, split: str, arena: Arena = RULES["v1"]) -> list[Start]:
    starts = []
    for seed in range(first_seed, first_seed + rounds):
        game = episode(seed, split, arena)
        wins = tuple(review(episode(seed, split, arena), call)[-1].winner == "Attackers" for call in CALLS)
        starts.append(Start(observed_key(game), layout_key(game), wins))
    return starts


def best_call(totals: list[int]) -> int:
    # Ties resolve to the earliest call so the fit is deterministic.
    return max(range(len(totals)), key=lambda index: (totals[index], -index))


def fit(starts: list[Start], key: Callable[[Start], tuple]) -> dict[tuple, int]:
    totals: dict[tuple, list[int]] = defaultdict(lambda: [0] * len(CALLS))
    for start in starts:
        for index, won in enumerate(start.wins):
            totals[key(start)][index] += won
    return {cell: best_call(values) for cell, values in totals.items()}


@dataclass(frozen=True)
class Report:
    rules: str
    split: str
    calibration_seed: int
    evaluation_seed: int
    rounds: int
    observed_cells: int
    layout_cells: int
    fixed_calls: dict[str, float]
    blind: float
    observed: float
    layout_only: float
    layout_oracle: float
    in_sample_oracle: float
    hindsight_bound: float
    observed_gain: float
    observed_gain_se: float
    layout_gain: float
    layout_gain_se: float
    oracle_fallbacks: int


def paired(left: list[bool], right: list[bool]) -> tuple[float, float]:
    """Mean and standard error of a matched win-rate difference."""
    diffs = [int(a) - int(b) for a, b in zip(left, right)]
    count = len(diffs)
    mean = sum(diffs) / count
    variance = sum((value - mean) ** 2 for value in diffs) / max(1, count - 1)
    return mean, sqrt(variance / count)


def measure(
    split: str, rounds: int, calibration_seed: int, evaluation_seed: int, rules: str = "v1",
) -> Report:
    arena = arena_for(rules)
    calibration = collect(calibration_seed, rounds, split, arena)
    evaluation = collect(evaluation_seed, rounds, split, arena)
    blind = best_call([sum(start.wins[i] for start in calibration) for i in range(len(CALLS))])
    observed = fit(calibration, lambda start: start.observed)
    oracle = fit(calibration, lambda start: (start.observed, start.layout))
    by_layout = fit(calibration, lambda start: start.layout)
    in_sample = sum(start.wins[oracle[(start.observed, start.layout)]] for start in calibration) / rounds
    fallbacks = 0
    picks = {"blind": [], "observed": [], "layout": [], "oracle": []}
    for start in evaluation:
        observed_index = observed.get(start.observed, blind)
        oracle_index = oracle.get((start.observed, start.layout))
        if oracle_index is None:
            fallbacks += 1
            oracle_index = observed_index
        picks["blind"].append(start.wins[blind])
        picks["observed"].append(start.wins[observed_index])
        picks["layout"].append(start.wins[by_layout.get(start.layout, blind)])
        picks["oracle"].append(start.wins[oracle_index])
    observed_gain, observed_se = paired(picks["observed"], picks["blind"])
    layout_gain, layout_se = paired(picks["oracle"], picks["observed"])
    return Report(
        rules, split, calibration_seed, evaluation_seed, rounds,
        len({start.observed for start in calibration}),
        len({(start.observed, start.layout) for start in calibration}),
        {call.value: sum(start.wins[i] for start in evaluation) / rounds for i, call in enumerate(CALLS)},
        sum(picks["blind"]) / rounds,
        sum(picks["observed"]) / rounds,
        sum(picks["layout"]) / rounds,
        sum(picks["oracle"]) / rounds,
        in_sample,
        sum(any(start.wins) for start in evaluation) / rounds,
        observed_gain, observed_se, layout_gain, layout_se, fallbacks,
    )


def display(report: Report) -> None:
    print(f"Rules {report.rules}, split {report.split}: {report.rounds} calibration and {report.rounds} evaluation starts")
    print(f"Observation cells {report.observed_cells}, observation-and-layout cells {report.layout_cells}")
    for name, rate in report.fixed_calls.items():
        print(f"  always {name:<14} {rate:.1%}")
    print(f"  blind (calibrated)     {report.blind:.1%}")
    print(f"  observation table      {report.observed:.1%}")
    print(f"  layout only            {report.layout_only:.1%}")
    print(f"  layout oracle          {report.layout_oracle:.1%}  ({report.oracle_fallbacks} unseen cells fell back)")
    print(f"  in-sample oracle       {report.in_sample_oracle:.1%}  (upper bound, scored on calibration seeds)")
    print(f"  per-seed hindsight     {report.hindsight_bound:.1%}")
    print(f"Observation gain over blind  {report.observed_gain:+.1%} (SE {report.observed_gain_se:.1%})")
    print(f"Layout gain over observation {report.layout_gain:+.1%} (SE {report.layout_gain_se:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--rounds", type=int, default=4000)
    parser.add_argument("--calibration-seed", type=int, default=96_000_000)
    parser.add_argument("--seed", type=int, default=97_000_000)
    parser.add_argument("--rules", choices=tuple(RULES), default="v1")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if abs(args.seed - args.calibration_seed) < args.rounds:
        parser.error("calibration and evaluation seed ranges must not overlap")
    report = measure(args.split, args.rounds, args.calibration_seed, args.seed, args.rules)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
