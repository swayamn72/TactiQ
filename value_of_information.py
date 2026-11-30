"""Measure how much a first call could gain from observations and hidden layouts.

Every start is played under all five review calls with the same seed.
`--fakes` adds two fake-then-hit branches: the team walks toward one site
entry for `--fake-ticks` ticks, then commits to the other site. Tabular
callers are fit on calibration seeds and scored on separate evaluation
seeds:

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
from scenarios import committed_caller
from tactiq import Call, Round, play_round

CALLS = tuple(BRANCHES.values())
FAKES = {"fake-a-hit-b": (Call.SCOUT_A, Call.B), "fake-b-hit-a": (Call.SCOUT_B, Call.A)}


def fake(game: Round, show: Call, hit: Call, ticks: int) -> list:
    """Walk toward one entry for a few ticks to draw a rotation, then commit to the other site."""
    frames = [game.frame()]
    for _ in range(ticks):
        if game.winner is not None:
            break
        frames.append(game.step(show))
    if game.winner is None:
        frames.extend(play_round(game, committed_caller(hit))[1:])
    return frames


@dataclass(frozen=True)
class Options:
    rules: str = "v1"
    attackers: int = 3
    contact_probability: float | None = None
    fakes: bool = False
    fake_ticks: int = 4

    def arena(self) -> Arena:
        if self.contact_probability is None:
            return arena_for(self.rules)
        return arena_for(self.rules, contact_probability=self.contact_probability)

    def actions(self) -> dict[str, Callable[[Round], list]]:
        actions = {name: (lambda game, call=call: review(game, call)) for name, call in BRANCHES.items()}
        if self.fakes:
            for name, (show, hit) in FAKES.items():
                actions[name] = lambda game, show=show, hit=hit: fake(game, show, hit, self.fake_ticks)
        return actions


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


def episode(seed: int, split: str, arena: Arena, attackers: int = 3) -> Round:
    """A broad-curriculum geometry start. All attackers begin at the same entry zone."""
    game = geometry_episode(seed, split)
    game.arena = arena
    for index, player in enumerate(game.attackers):
        player.alive = index < attackers
    return game


@dataclass
class RotationLog:
    """How often defender rotations fired per action, and how many ticks after the start."""
    fired: dict[str, int]
    delay_total: dict[str, int]


def collect(
    first_seed: int, rounds: int, split: str, options: Options = Options(), log: RotationLog | None = None,
) -> list[Start]:
    arena, actions = options.arena(), options.actions()
    starts = []
    for seed in range(first_seed, first_seed + rounds):
        game = episode(seed, split, arena, options.attackers)
        wins = []
        for name, action in actions.items():
            branch = episode(seed, split, arena, options.attackers)
            start_tick = branch.tick
            wins.append(action(branch)[-1].winner == "Attackers")
            if log is not None and branch.rotate_at is not None and branch.rotate_at <= branch.tick:
                log.fired[name] = log.fired.get(name, 0) + 1
                log.delay_total[name] = log.delay_total.get(name, 0) + branch.rotate_at - start_tick
        starts.append(Start(observed_key(game), layout_key(game), tuple(wins)))
    return starts


def best_call(totals: list[int]) -> int:
    # Ties resolve to the earliest call so the fit is deterministic.
    return max(range(len(totals)), key=lambda index: (totals[index], -index))


def fit(starts: list[Start], key: Callable[[Start], tuple]) -> dict[tuple, int]:
    totals: dict[tuple, list[int]] = defaultdict(lambda: [0] * len(starts[0].wins))
    for start in starts:
        for index, won in enumerate(start.wins):
            totals[key(start)][index] += won
    return {cell: best_call(values) for cell, values in totals.items()}


@dataclass(frozen=True)
class Report:
    rules: str
    attackers: int
    contact_probability: float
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
    layout_only_gain: float
    layout_only_gain_se: float
    oracle_fallbacks: int
    rotations_fired: dict[str, float]
    rotation_ticks: dict[str, float]


def paired(left: list[bool], right: list[bool]) -> tuple[float, float]:
    """Mean and standard error of a matched win-rate difference."""
    diffs = [int(a) - int(b) for a, b in zip(left, right)]
    count = len(diffs)
    mean = sum(diffs) / count
    variance = sum((value - mean) ** 2 for value in diffs) / max(1, count - 1)
    return mean, sqrt(variance / count)


def measure(
    split: str, rounds: int, calibration_seed: int, evaluation_seed: int, options: Options = Options(),
) -> Report:
    names = tuple(options.actions())
    calibration = collect(calibration_seed, rounds, split, options)
    log = RotationLog({}, {})
    evaluation = collect(evaluation_seed, rounds, split, options, log)
    blind = best_call([sum(start.wins[i] for start in calibration) for i in range(len(names))])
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
    layout_only_gain, layout_only_se = paired(picks["layout"], picks["blind"])
    return Report(
        options.rules, options.attackers, options.arena().contact_probability, split,
        calibration_seed, evaluation_seed, rounds,
        len({start.observed for start in calibration}),
        len({(start.observed, start.layout) for start in calibration}),
        {name: sum(start.wins[i] for start in evaluation) / rounds for i, name in enumerate(names)},
        sum(picks["blind"]) / rounds,
        sum(picks["observed"]) / rounds,
        sum(picks["layout"]) / rounds,
        sum(picks["oracle"]) / rounds,
        in_sample,
        sum(any(start.wins) for start in evaluation) / rounds,
        observed_gain, observed_se, layout_gain, layout_se, layout_only_gain, layout_only_se, fallbacks,
        {name: log.fired.get(name, 0) / rounds for name in names},
        {name: log.delay_total[name] / log.fired[name] for name in log.fired},
    )


def display(report: Report) -> None:
    print(
        f"Rules {report.rules} (contact {report.contact_probability}, {report.attackers} attackers), "
        f"split {report.split}: {report.rounds} calibration and {report.rounds} evaluation starts"
    )
    print(f"Observation cells {report.observed_cells}, observation-and-layout cells {report.layout_cells}")
    for name, rate in report.fixed_calls.items():
        print(f"  always {name:<14} {rate:.1%}")
    print(f"  blind (calibrated)     {report.blind:.1%}")
    print(f"  observation table      {report.observed:.1%}")
    print(f"  layout only            {report.layout_only:.1%}")
    print(f"  layout oracle          {report.layout_oracle:.1%}  ({report.oracle_fallbacks} unseen cells fell back)")
    print(f"  in-sample oracle       {report.in_sample_oracle:.1%}  (upper bound, scored on calibration seeds)")
    print(f"  per-seed hindsight     {report.hindsight_bound:.1%}")
    if any(report.rotations_fired.values()):
        print("Rotations fired: " + ", ".join(
            f"{name} {rate:.0%} at +{report.rotation_ticks.get(name, 0):.1f} ticks"
            for name, rate in report.rotations_fired.items()
        ))
    print(f"Observation gain over blind  {report.observed_gain:+.1%} (SE {report.observed_gain_se:.1%})")
    print(f"Layout gain over observation {report.layout_gain:+.1%} (SE {report.layout_gain_se:.1%})")
    print(f"Layout-only gain over blind  {report.layout_only_gain:+.1%} (SE {report.layout_only_gain_se:.1%})")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), default="eval")
    parser.add_argument("--rounds", type=int, default=4000)
    parser.add_argument("--calibration-seed", type=int, default=96_000_000)
    parser.add_argument("--seed", type=int, default=97_000_000)
    parser.add_argument("--rules", choices=tuple(RULES), default="v1")
    parser.add_argument("--attackers", type=int, default=3, choices=range(1, 6))
    parser.add_argument("--contact-rate", type=float)
    parser.add_argument("--fakes", action="store_true")
    parser.add_argument("--fake-ticks", type=int, default=4)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if abs(args.seed - args.calibration_seed) < args.rounds:
        parser.error("calibration and evaluation seed ranges must not overlap")
    options = Options(args.rules, args.attackers, args.contact_rate, args.fakes, args.fake_ticks)
    report = measure(args.split, args.rounds, args.calibration_seed, args.seed, options)
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
