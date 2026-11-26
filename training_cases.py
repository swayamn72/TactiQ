"""Synthetic episode sampling and decision transitions, without RL dependencies."""

import argparse
from collections.abc import Callable
from random import Random

from scenarios import Scenario, committed_caller, first_call
from tactiq import Call, Observation, Round

ACTIONS = (Call.A, Call.B, Call.HOLD)
TRAIN_CASES = tuple(
    Scenario(clock, age, setups, zone)
    for clock in (4, 7, 12, 18, 24)
    for zone in ("A Entry", "West")
    for age, setups in ((0, ("a-heavy",)), (5, ("a-heavy", "b-heavy", "balanced")))
)
EVAL_CASES = tuple(
    Scenario(clock, age, setups, zone)
    for clock in (5, 9, 15, 21)
    for zone in ("A Entry", "Courtyard")
    for age, setups in ((0, ("a-heavy",)), (7, ("a-heavy", "b-heavy", "balanced")))
)


def episode(seed: int, split: str) -> Round:
    cases = TRAIN_CASES if split == "train" else EVAL_CASES
    rng = Random(seed)
    return rng.choice(cases).start(rng.getrandbits(64))


def advance(game: Round, action: Call) -> Observation:
    if action == Call.HOLD:
        return game.step(Call.HOLD).attackers
    caller = committed_caller(action)
    obs = game.observe()
    while game.winner is None:
        obs = game.step(caller(obs)).attackers
    return obs


def clock_aware(obs: Observation, has_waited: bool) -> Call:
    call = first_call("clock-aware", obs)
    if call == Call.HOLD and has_waited:
        return Call.A
    return call


BASELINES = {
    "Fixed A": lambda obs, waited: Call.A,
    "Fixed B": lambda obs, waited: Call.B,
    "Clock-aware": clock_aware,
}


def evaluate(
    policies: dict[str, Callable[[Observation, bool], Call]], rounds: int,
    first_seed: int = 10_000_000,
    start: Callable[[int, str], Round] = episode,
) -> None:
    for name, policy in policies.items():
        wins = 0
        for seed in range(first_seed, first_seed + rounds):
            game = start(seed, "eval")
            waited = False
            while game.winner is None:
                call = policy(game.observe(), waited)
                advance(game, call)
                waited = waited or call == Call.HOLD
            wins += game.winner == "Attackers"
        print(f"{name:<12} {wins:>4}/{rounds} ({wins / rounds:.1%})")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=400)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    evaluate(BASELINES, args.rounds)
