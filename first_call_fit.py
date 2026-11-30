"""Fit a first-call model from paired synthetic 3D outcomes."""

import argparse
import json
from collections import Counter
from dataclasses import asdict, dataclass
from math import exp
from pathlib import Path
from random import Random

from map_curriculum import geometry_episode, site_features, travel_caller
from round_review import BRANCHES, review
from tactiq import Call, Observation
from train_local import Policy, dot
from training_cases import run_policy

CALLS = tuple(BRANCHES.values())


def sigmoid(value: float) -> float:
    clipped = max(-40, min(40, value))
    return 1 / (1 + exp(-clipped))


@dataclass
class FirstCallModel:
    weights: list[list[float]]

    def scores(self, obs: Observation) -> dict[Call, float]:
        inputs = site_features(obs)
        return {call: sigmoid(dot(weights, inputs)) for call, weights in zip(CALLS, self.weights)}

    def choose(self, obs: Observation) -> Call:
        scores = self.scores(obs)
        return max(scores, key=scores.__getitem__)


def sample(seed: int) -> tuple[tuple[float, ...], tuple[bool, ...]]:
    inputs = site_features(geometry_episode(seed, "train").observe())
    outcomes = tuple(
        review(geometry_episode(seed, "train"), call)[-1].winner == "Attackers"
        for call in CALLS
    )
    return inputs, outcomes


def fit(samples: list[tuple[tuple[float, ...], tuple[bool, ...]]], seed: int) -> FirstCallModel:
    rng = Random(seed)
    count = len(samples[0][0])
    model = FirstCallModel([[0.0] * count for _ in CALLS])
    order = list(range(len(samples)))
    for epoch in range(18):
        rng.shuffle(order)
        rate = 0.025 / (1 + 0.15 * epoch)
        for sample_idx in order:
            inputs, outcomes = samples[sample_idx]
            for weights, won in zip(model.weights, outcomes):
                residual = won - sigmoid(dot(weights, inputs))
                for i, value in enumerate(inputs):
                    weights[i] += rate * (residual * value - 0.0005 * weights[i])
    return model


def evaluate(model: FirstCallModel, rounds: int, first_seed: int, ppo: Policy | None = None) -> None:
    wins = Counter()
    first_calls = Counter()
    changed = Counter()
    for seed in range(first_seed, first_seed + rounds):
        case = geometry_episode(seed, "eval")
        obs = case.observe()
        candidate = model.choose(obs)
        shortest = travel_caller(obs, False)
        first_calls[candidate] += 1
        outcomes = {
            call: review(geometry_episode(seed, "eval"), call)[-1].winner == "Attackers"
            for call in {candidate, shortest, Call.HOLD}
        }
        for name, call in (
            ("Fitted first call", candidate), ("Shortest route", shortest), ("Hold then read", Call.HOLD),
        ):
            wins[name] += outcomes[call]
        if ppo:
            wins["PPO"] += run_policy(case, ppo.choose) == "Attackers"
        changed["gained"] += outcomes[candidate] and not outcomes[shortest]
        changed["lost"] += outcomes[shortest] and not outcomes[candidate]
    for name, count in wins.items():
        print(f"{name:<17} {count:>4}/{rounds} ({count / rounds:.1%})")
    print("Fitted first calls: " + ", ".join(f"{call.value}={first_calls[call]}" for call in CALLS))
    print(f"Matched wins gained/lost vs shortest route: {changed['gained']}/{changed['lost']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=3600)
    parser.add_argument("--rounds", type=int, default=1200)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--eval-seed", type=int, default=91_000_000)
    parser.add_argument("--ppo-checkpoint", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--load", type=Path)
    args = parser.parse_args()
    if args.samples < 1 or args.rounds < 1:
        parser.error("--samples and --rounds must be positive")
    if args.load:
        model = FirstCallModel(**json.loads(args.load.read_text(encoding="utf-8")))
    else:
        rng = Random(args.seed)
        samples = [sample(rng.getrandbits(64)) for _ in range(args.samples)]
        model = fit(samples, args.seed)
        print(f"Fitted on {args.samples} synthetic starts with all {len(CALLS)} first calls")
        if args.output:
            args.output.write_text(json.dumps(asdict(model), indent=2) + "\n", encoding="utf-8")
    ppo = Policy(**json.loads(args.ppo_checkpoint.read_text(encoding="utf-8"))) if args.ppo_checkpoint else None
    evaluate(model, args.rounds, args.eval_seed, ppo)


if __name__ == "__main__":
    main()
