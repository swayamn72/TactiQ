"""Measure how much the second decision could gain from hidden-layout knowledge.

At the first call the attacker observation is the same for every layout, so
belief about the layout can only matter later. This script plays the review
openers (hold for one tick, solo scout A, solo scout B) up to the point where
`review()` makes its follow-up commit, deep-copies the round there (including
its random state) and plays both commits from the copies. The follow-ups
therefore share random numbers.

Follow-up callers are fit on calibration seeds and scored on separate
evaluation seeds:

- script: the existing `choose_from_sightings` follow-up
- fixed: the best single site per opener
- observed: the best site per opener and attacker-observation cell
- layout: the best site per opener and initial layout (an oracle)
- observed + layout: the best site per opener, observation cell and layout
- belief (with `--belief`): QMDP over the layout posterior from `belief.py`,
  choosing the site with the highest posterior-weighted calibration win rate
  per opener and layout

The headroom for a belief caller is the layout oracle minus the script.
"""

import argparse
import json
from collections import defaultdict
from copy import deepcopy
from dataclasses import asdict, dataclass
from math import sqrt
from typing import Callable

from belief import LayoutBelief
from round_review import choose_from_sightings
from rules import RULES
from scenarios import committed_caller
from tactiq import SITE_ENTRIES, SOLO_SITES, Call, Round, play_round
from value_of_information import Options, episode, layout_key, observed_key

OPENERS = {"hold": Call.HOLD, "scout-a": Call.SOLO_A, "scout-b": Call.SOLO_B}
SITE_CALLS = (Call.A, Call.B)


def open_round(game: Round, opener: Call, belief: LayoutBelief | None = None) -> None:
    """Play the opener exactly as `review()` does, stopping at its follow-up decision."""
    if opener == Call.HOLD:
        obs = game.step(opener).attackers
        if belief is not None:
            belief.update(opener, obs)
        return
    entry = SITE_ENTRIES[SOLO_SITES[opener]]
    while game.winner is None:
        obs = game.step(opener).attackers
        if belief is not None:
            belief.update(opener, obs)
        if dict(obs.teammates).get(obs.scout) in (None, entry) or obs.scout_reports:
            return


@dataclass(frozen=True)
class Decision:
    opener: str
    observed: tuple
    layout: tuple[str, ...]
    script: int
    wins: tuple[bool, bool]
    posterior: tuple[tuple[tuple[str, ...], float], ...] = ()


def collect(
    first_seed: int, rounds: int, split: str, options: Options, with_belief: bool = False,
) -> list[Decision]:
    arena = options.arena()
    decisions = []
    for seed in range(first_seed, first_seed + rounds):
        for name, opener in OPENERS.items():
            game = episode(seed, split, arena, options.attackers)
            layout = layout_key(game)
            belief = LayoutBelief.start(game) if with_belief else None
            open_round(game, opener, belief)
            if game.winner is not None:
                continue
            obs = game.observe()
            script = SITE_CALLS.index(choose_from_sightings(obs))
            wins = tuple(
                play_round(deepcopy(game), committed_caller(site))[-1].winner == "Attackers"
                for site in SITE_CALLS
            )
            posterior = tuple(sorted(belief.by_key().items())) if belief else ()
            decisions.append(Decision(name, observed_key(game), layout, script, wins, posterior))
    return decisions


def fit(decisions: list[Decision], key: Callable[[Decision], tuple]) -> dict[tuple, int]:
    totals: dict[tuple, list[int]] = defaultdict(lambda: [0, 0])
    for decision in decisions:
        for index, won in enumerate(decision.wins):
            totals[key(decision)][index] += won
    return {cell: int(values[1] > values[0]) for cell, values in totals.items()}


def paired(left: list[bool], right: list[bool]) -> tuple[float, float]:
    diffs = [int(a) - int(b) for a, b in zip(left, right)]
    mean = sum(diffs) / len(diffs)
    variance = sum((d - mean) ** 2 for d in diffs) / max(1, len(diffs) - 1)
    return mean, sqrt(variance / len(diffs))


@dataclass(frozen=True)
class OpenerReport:
    opener: str
    decisions: int
    script: float
    fixed: float
    observed: float
    layout: float
    observed_layout: float
    hindsight: float
    script_vs_fixed: tuple[float, float]
    observed_vs_script: tuple[float, float]
    layout_vs_script: tuple[float, float]
    observed_layout_vs_script: tuple[float, float]
    gate_passed: bool
    belief: float | None = None
    belief_vs_script: tuple[float, float] | None = None
    belief_vs_observed: tuple[float, float] | None = None
    gap_closed: float | None = None
    mass_on_truth: float | None = None


@dataclass(frozen=True)
class Report:
    rules: str
    attackers: int
    split: str
    calibration_seed: int
    evaluation_seed: int
    rounds: int
    openers: list[OpenerReport]
    calibration_split: str = "train"


KEYS: dict[str, Callable[[Decision], tuple]] = {
    "fixed": lambda d: (d.opener,),
    "observed": lambda d: (d.opener, d.observed),
    "layout": lambda d: (d.opener, d.layout),
    "observed_layout": lambda d: (d.opener, d.observed, d.layout),
}


def site_rates(decisions: list[Decision]) -> dict[tuple, tuple[float, float]]:
    """Calibration win rate of each site per (opener, layout): the Q values for QMDP."""
    totals: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0])
    for d in decisions:
        cell = totals[(d.opener, d.layout)]
        cell[0] += d.wins[0]
        cell[1] += d.wins[1]
        cell[2] += 1
    return {key: (a / n, b / n) for key, (a, b, n) in totals.items()}


def qmdp(decision: Decision, rates: dict[tuple, tuple[float, float]], fallback: int) -> int:
    values = [0.0, 0.0]
    for layout, p in decision.posterior:
        rate = rates.get((decision.opener, layout))
        if rate is not None:
            values[0] += p * rate[0]
            values[1] += p * rate[1]
    if values[0] == values[1]:
        return fallback
    return int(values[1] > values[0])


def measure(
    split: str, rounds: int, calibration_seed: int, evaluation_seed: int, options: Options,
    with_belief: bool = False, calibration_split: str | None = None, calibration_rounds: int | None = None,
) -> Report:
    """`calibration_split` lets tables and Q values come from another layout pool (misspecification test).
    `calibration_rounds` fits on fewer starts than are evaluated (data-efficiency comparison)."""
    calibration = collect(calibration_seed, calibration_rounds or rounds, calibration_split or split, options)
    evaluation = collect(evaluation_seed, rounds, split, options, with_belief)
    tables = {name: fit(calibration, key) for name, key in KEYS.items()}
    rates = site_rates(calibration)
    reports = []
    for opener in OPENERS:
        cases = [d for d in evaluation if d.opener == opener]
        picks: dict[str, list[bool]] = {"script": [d.wins[d.script] for d in cases]}
        for name, key in KEYS.items():
            fallback = tables["fixed"].get((opener,), 0)
            backup = {"observed_layout": "layout"}
            picks[name] = []
            for d in cases:
                choice = tables[name].get(key(d))
                if choice is None and name in backup:
                    choice = tables[backup[name]].get(KEYS[backup[name]](d))
                picks[name].append(d.wins[fallback if choice is None else choice])
        count = len(cases)
        rate = {name: sum(values) / count for name, values in picks.items()}
        layout_gain = paired(picks["layout"], picks["script"])
        extra = {}
        if with_belief:
            fallback = tables["fixed"].get((opener,), 0)
            picks["belief"] = [d.wins[qmdp(d, rates, fallback)] for d in cases]
            belief_rate = sum(picks["belief"]) / count
            gap = rate["layout"] - rate["script"]
            extra = dict(
                belief=belief_rate,
                belief_vs_script=paired(picks["belief"], picks["script"]),
                belief_vs_observed=paired(picks["belief"], picks["observed"]),
                gap_closed=(belief_rate - rate["script"]) / gap if gap else None,
                mass_on_truth=sum(dict(d.posterior).get(d.layout, 0.0) for d in cases) / count,
            )
        reports.append(OpenerReport(
            opener, count, rate["script"], rate["fixed"], rate["observed"], rate["layout"],
            rate["observed_layout"], sum(any(d.wins) for d in cases) / count,
            paired(picks["script"], picks["fixed"]), paired(picks["observed"], picks["script"]),
            layout_gain, paired(picks["observed_layout"], picks["script"]),
            layout_gain[0] >= 0.02 and layout_gain[0] > 2 * layout_gain[1], **extra,
        ))
    return Report(
        options.rules, options.attackers, split, calibration_seed, evaluation_seed, rounds, reports,
        calibration_split or split,
    )


def display(report: Report) -> None:
    print(
        f"Rules {report.rules}, {report.attackers} attackers, evaluation split {report.split}, "
        f"calibration split {report.calibration_split}: "
        f"{report.rounds} calibration and {report.rounds} evaluation starts"
    )
    for r in report.openers:
        print(f"\nOpener {r.opener}: {r.decisions} follow-up decisions")
        print(f"  scripted follow-up     {r.script:.1%}")
        print(f"  best fixed site        {r.fixed:.1%}")
        print(f"  observation table      {r.observed:.1%}")
        print(f"  layout oracle          {r.layout:.1%}")
        print(f"  observation + layout   {r.observed_layout:.1%}")
        print(f"  better site hindsight  {r.hindsight:.1%}")
        for label, (gain, se) in (
            ("script vs fixed", r.script_vs_fixed), ("observation vs script", r.observed_vs_script),
            ("layout vs script", r.layout_vs_script), ("obs + layout vs script", r.observed_layout_vs_script),
        ):
            print(f"  {label:<24}{gain:+.1%} (SE {se:.1%})")
        print(f"  gate (layout vs script >= 2 pp and > 2 SE): {'pass' if r.gate_passed else 'fail'}")
        if r.belief is not None:
            print(f"  belief QMDP follow-up  {r.belief:.1%}  (mean posterior on true layout {r.mass_on_truth:.2f})")
            print(f"  belief vs script        {r.belief_vs_script[0]:+.1%} (SE {r.belief_vs_script[1]:.1%})")
            print(f"  belief vs observation   {r.belief_vs_observed[0]:+.1%} (SE {r.belief_vs_observed[1]:.1%})")
            if r.gap_closed is not None:
                print(f"  share of script-to-oracle gap closed: {r.gap_closed:.0%}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--split", choices=("train", "eval"), default="train")
    parser.add_argument("--rounds", type=int, default=4000)
    parser.add_argument("--calibration-seed", type=int, default=110_000_000)
    parser.add_argument("--seed", type=int, default=111_000_000)
    parser.add_argument("--rules", choices=tuple(RULES), default="approach-range")
    parser.add_argument("--attackers", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--calibration-split", choices=("train", "eval"), help="defaults to --split")
    parser.add_argument("--calibration-rounds", type=int, help="calibration starts; defaults to --rounds")
    parser.add_argument("--belief", action="store_true", help="also score the QMDP belief follow-up")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if abs(args.seed - args.calibration_seed) < max(args.rounds, args.calibration_rounds or 0):
        parser.error("calibration and evaluation seed ranges must not overlap")
    report = measure(
        args.split, args.rounds, args.calibration_seed, args.seed, Options(args.rules, args.attackers), args.belief,
        args.calibration_split, args.calibration_rounds,
    )
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        display(report)


if __name__ == "__main__":
    main()
