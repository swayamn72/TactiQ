"""Compare PPO exploration settings on matched training seeds."""

import argparse
from collections.abc import Callable
from dataclasses import dataclass
from itertools import product
from statistics import mean

from diagnostic_curriculum import strong_episode, strong_revealed_episode, strong_scouting_script
from tactiq import Call, Observation
from train_local import train
from training_cases import advance, run_policy


@dataclass
class Score:
    wins: int = 0
    early: int = 0
    late: int = 0
    early_wait: int = 0
    late_wait: int = 0
    correct_after_wait: int = 0


def score(choose: Callable[[Observation, bool], Call], first_seed: int, rounds: int) -> Score:
    result = Score()
    for seed in range(first_seed, first_seed + rounds):
        game = strong_episode(seed, "eval")
        obs = game.observe()
        early = obs.time_left >= 16
        first = choose(obs, False)
        result.early += early
        result.late += not early
        result.early_wait += early and first == Call.HOLD
        result.late_wait += not early and first == Call.HOLD
        if early and first == Call.HOLD:
            after_wait = advance(game, first)
            result.correct_after_wait += (
                choose(after_wait, True) == strong_scouting_script(after_wait, True)
            )
            result.wins += run_policy(game, lambda obs, _: choose(obs, True)) == "Attackers"
        else:
            result.wins += run_policy(game, choose) == "Attackers"
    return result


def clock_only(obs: Observation, waited: bool) -> Call:
    return Call.B if obs.time_left >= 16 else Call.A


def print_score(label: str, item: Score, rounds: int) -> None:
    print(
        f"{label:<16} {item.wins:>4}/{rounds} ({item.wins / rounds:>5.1%})"
        f"   {item.early_wait:>4}/{item.early:<4}   {item.late_wait:>4}/{item.late:<4}"
        f"   {item.correct_after_wait:>4}/{item.early_wait:<4}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[7, 11, 23, 37])
    parser.add_argument("--bonuses", nargs="+", type=float, default=[0.0, 0.03])
    parser.add_argument("--steps", type=int, default=60_000)
    parser.add_argument("--rounds", type=int, default=900)
    parser.add_argument("--eval-seed", type=int, default=73_000_000)
    args = parser.parse_args()
    if args.steps < 1 or args.rounds < 1 or any(not 0 <= b < float("inf") for b in args.bonuses):
        parser.error("use positive steps and rounds and finite, nonnegative bonuses")
    print("Policy                Win rate      Wait early  Wait late  Correct after wait", flush=True)
    print_score("Clock only", score(clock_only, args.eval_seed, args.rounds), args.rounds)
    print_score("Scripted scout", score(strong_scouting_script, args.eval_seed, args.rounds), args.rounds)
    scores = {}
    for bonus, seed in product(args.bonuses, args.seeds):
        model = train(args.steps, seed, strong_episode, strong_revealed_episode, bonus)
        item = score(model.choose, args.eval_seed, args.rounds)
        scores.setdefault(bonus, []).append(item)
        print_score(f"{bonus:g} / seed {seed}", item, args.rounds)
    for bonus, items in scores.items():
        consistent = sum(
            item.early_wait == item.early and item.late_wait == 0
            and item.correct_after_wait == item.early_wait for item in items
        )
        print(
            f"Entropy {bonus:g}: mean win rate {mean(item.wins for item in items) / args.rounds:.1%}; "
            f"{consistent}/{len(items)} seeds matched the scout's calls."
        )


if __name__ == "__main__":
    main()
