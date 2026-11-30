"""Train a small clipped PPO policy with the Python standard library."""

import argparse
import json
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass
from math import exp, log
from pathlib import Path
from random import Random
from statistics import mean, pstdev
from time import perf_counter

from diagnostic_curriculum import (
    DIAGNOSTIC_BASELINES, diagnostic_episode, revealed_episode, strong_episode,
    strong_revealed_episode, strong_scouting_script,
)
from map_curriculum import (
    broad_episode, geometry_episode, map_episode, map_warmup, site_features, travel_caller,
)
from round_review import review_wait_caller

from scenarios import SCENARIOS, committed_caller, travel_ticks
from tactiq import PLANT_TICKS, ROUND_TICKS, Call, Observation, Round, display, play_round
from training_cases import ACTIONS, BASELINES, advance, episode, evaluate
from wait_cases import WAIT_BASELINES, wait_episode

ROLLOUT_STEPS = 512
BATCH_SIZE = 64
CLIP = 0.2
GAE_LAMBDA = 0.95
FEATURE_COUNT = 19


def features(obs: Observation) -> tuple[float, ...]:
    carrier = next(
        (zone for name, zone in obs.teammates if obs.spike == f"carried by {name}"),
        None,
    )
    slack_a, slack_b = (
        obs.time_left - travel_ticks(carrier, site) - PLANT_TICKS + 1
        if carrier else -1 for site in ("A Site", "B Site")
    )
    recent = [s for s in obs.last_seen if obs.tick - s.tick <= 1]
    seen_a = sum(s.zone == "A Site" for s in recent)
    seen_b = sum(s.zone == "B Site" for s in recent)
    stale_a = sum(s.zone == "A Site" and s not in recent for s in obs.last_seen)
    return (
        1.0, obs.time_left / ROUND_TICKS, max(-1, min(1, slack_a / 15)),
        max(-1, min(1, slack_b / 15)), float(slack_a >= 0), float(slack_b >= 0),
        seen_a / 5, seen_b / 5, stale_a / 5, float(not recent),
        seen_a / 5 if slack_b >= 0 else 0.0, float(carrier == "A Entry"),
        float(seen_a == 2), float(not recent and slack_b >= 3),
        float(seen_a == 2 and slack_b >= 2),
        float(seen_a >= 4), float(not recent and slack_b >= 4),
        float("A Site" in obs.visible_sites),
        float("A Site" in obs.visible_sites and seen_a == 0),
    )


def dot(weights: list[float], inputs: tuple[float, ...]) -> float:
    return sum(weight * value for weight, value in zip(weights, inputs))


@dataclass
class Policy:
    actor: list[list[float]]
    critic: list[float]
    encoder: str = "legacy"

    def encode(self, obs: Observation) -> tuple[float, ...]:
        return site_features(obs) if self.encoder == "site-symmetric" else features(obs)

    def probabilities(self, inputs: tuple[float, ...]) -> list[float]:
        logits = [dot(weights, inputs) for weights in self.actor]
        maximum = max(logits)
        scores = [exp(logit - maximum) for logit in logits]
        total = sum(scores)
        return [score / total for score in scores]

    def choose(self, obs: Observation, waited: bool) -> Call:
        probabilities = self.probabilities(self.encode(obs))
        return ACTIONS[max(range(len(ACTIONS)), key=probabilities.__getitem__)]


@dataclass
class Transition:
    inputs: tuple[float, ...]
    action: int
    probability: float
    value: float
    reward: float
    done: bool
    advantage: float = 0.0
    target: float = 0.0


def assign_advantages(rollout: list[Transition], next_value: float) -> None:
    gae = 0.0
    for transition in reversed(rollout):
        continuation = float(not transition.done)
        delta = transition.reward + continuation * next_value - transition.value
        gae = delta + continuation * GAE_LAMBDA * gae
        transition.advantage = gae
        transition.target = gae + transition.value
        next_value = transition.value
    advantages = [transition.advantage for transition in rollout]
    center, scale = mean(advantages), max(pstdev(advantages), 1e-8)
    for transition in rollout:
        transition.advantage = (transition.advantage - center) / scale


def optimize(
    policy: Policy, rollout: list[Transition], rng: Random, entropy_bonus: float = 0.0,
) -> None:
    count = len(policy.critic)
    for _ in range(4):
        rng.shuffle(rollout)
        for offset in range(0, len(rollout), BATCH_SIZE):
            batch = rollout[offset:offset + BATCH_SIZE]
            actor_grad = [[0.0] * count for _ in ACTIONS]
            critic_grad = [0.0] * count
            for transition in batch:
                probs = policy.probabilities(transition.inputs)
                ratio = probs[transition.action] / transition.probability
                advantage = transition.advantage
                clipped = (advantage >= 0 and ratio > 1 + CLIP) or (
                    advantage < 0 and ratio < 1 - CLIP
                )
                if entropy_bonus:
                    logs = [log(max(prob, 1e-300)) for prob in probs]
                    entropy = -sum(p * lp for p, lp in zip(probs, logs))
                for action, prob in enumerate(probs):
                    weight = 0.0
                    if not clipped:
                        weight = ratio * advantage * (float(action == transition.action) - prob)
                    if entropy_bonus:
                        weight -= entropy_bonus * prob * (logs[action] + entropy)
                    for index, value in enumerate(transition.inputs):
                        actor_grad[action][index] += weight * value
                residual = transition.target - dot(policy.critic, transition.inputs)
                for index, value in enumerate(transition.inputs):
                    critic_grad[index] += residual * value
            for index in range(count):
                policy.critic[index] += 0.08 * critic_grad[index] / len(batch)
                for action in range(len(ACTIONS)):
                    policy.actor[action][index] += 0.12 * actor_grad[action][index] / len(batch)


def train(
    steps: int, seed: int, start: Callable[[int, str], Round] = episode,
    warmup: Callable[[int, str], Round] | None = None,
    entropy_bonus: float = 0.0,
    encoder: str = "legacy",
) -> Policy:
    rng = Random(seed)
    sampler = warmup or start
    game = sampler(rng.getrandbits(64), "train")
    count = len(site_features(game.observe())) if encoder == "site-symmetric" else FEATURE_COUNT
    policy = Policy([[0.0] * count for _ in ACTIONS], [0.0] * count, encoder)
    for offset in range(0, steps, ROLLOUT_STEPS):
        if warmup is not None and offset >= steps // 4:
            sampler = start
        rollout = []
        for _ in range(min(ROLLOUT_STEPS, steps - offset)):
            inputs = policy.encode(game.observe())
            probabilities = policy.probabilities(inputs)
            action = rng.choices(range(len(ACTIONS)), probabilities)[0]
            advance(game, ACTIONS[action])
            done = game.winner is not None
            reward = (1.0 if game.winner == "Attackers" else -1.0) if done else 0.0
            rollout.append(
                Transition(inputs, action, probabilities[action], dot(policy.critic, inputs), reward, done)
            )
            if done:
                game = sampler(rng.getrandbits(64), "train")
        assign_advantages(rollout, dot(policy.critic, policy.encode(game.observe())))
        optimize(policy, rollout, rng, entropy_bonus)
    return policy


def audit_waits(
    policy: Policy, first_seed: int, rounds: int, start: Callable[[int, str], Round]
) -> None:
    by_clock: dict[int, Counter] = {}
    after_wait = Counter()
    for seed in range(first_seed, first_seed + rounds):
        game = start(seed, "eval")
        obs = game.observe()
        call = policy.choose(obs, False)
        by_clock.setdefault(obs.time_left, Counter())[call.value] += 1
        if call == Call.HOLD:
            obs = advance(game, call)
            sightings = sum(s.zone == "A Site" and s.tick == obs.tick for s in obs.last_seen)
            after_wait[sightings, policy.choose(obs, True).value] += 1
    for clock, calls in sorted(by_clock.items()):
        print(f"Ticks left {clock:2} | first calls " + ", ".join(
            f"{call.value}={calls[call.value]}" for call in ACTIONS
        ))
    for (sightings, action), count in sorted(after_wait.items()):
        print(f"After waiting, {sightings} fresh A sightings | {action}={count}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--eval-rounds", type=int, default=400)
    parser.add_argument("--eval-seed", type=int, default=10_000_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--entropy-bonus", type=float, default=0.0)
    parser.add_argument("--output", type=Path, default=Path("tactiq-local-ppo.json"))
    parser.add_argument("--load", type=Path, help="evaluate a saved local PPO checkpoint")
    parser.add_argument("--replay", choices=SCENARIOS, help="show the attacker replay for a scenario")
    parser.add_argument("--replay-eval-seed", type=int, help="replay a seed from the selected evaluation set")
    curricula = parser.add_mutually_exclusive_group()
    curricula.add_argument("--wait-curriculum", action="store_true", help="use the initial scouting cases")
    curricula.add_argument("--diagnostic-curriculum", action="store_true", help="use the diagnostic layouts")
    curricula.add_argument("--strong-scouting", action="store_true", help="use layouts with higher scouting value")
    curricula.add_argument("--map-curriculum", action="store_true", help="train on varied zones with symmetric inputs")
    curricula.add_argument("--broad-layouts", action="store_true", help="train on a wider set of hidden defender layouts")
    curricula.add_argument("--geometry-curriculum", action="store_true", help="train on the original 3D arena")
    args = parser.parse_args()
    if args.steps < 1 or args.eval_rounds < 1:
        parser.error("--steps and --eval-rounds must be positive")
    if not 0 <= args.entropy_bonus < float("inf"):
        parser.error("--entropy-bonus must be finite and nonnegative")
    start_episode, baselines = episode, BASELINES
    warmup = None
    encoder = "legacy"
    if args.wait_curriculum:
        start_episode, baselines = wait_episode, WAIT_BASELINES
    if args.diagnostic_curriculum:
        start_episode, baselines = diagnostic_episode, DIAGNOSTIC_BASELINES
        warmup = revealed_episode
    if args.strong_scouting:
        start_episode = strong_episode
        baselines = {**DIAGNOSTIC_BASELINES, "Scout if time": strong_scouting_script}
        warmup = strong_revealed_episode
    if args.map_curriculum:
        start_episode, warmup, encoder = map_episode, map_warmup, "site-symmetric"
    if args.broad_layouts:
        start_episode, warmup, encoder = broad_episode, map_warmup, "site-symmetric"
        baselines = {**BASELINES, "Shortest route": travel_caller}
    if args.geometry_curriculum:
        start_episode, encoder = geometry_episode, "site-symmetric"
        baselines = {**BASELINES, "Shortest route": travel_caller, "Hold then read": review_wait_caller}
    if args.load:
        policy = Policy(**json.loads(args.load.read_text(encoding="utf-8")))
    else:
        start = perf_counter()
        policy = train(args.steps, args.seed, start_episode, warmup, args.entropy_bonus, encoder)
        args.output.write_text(
            json.dumps(asdict(policy), indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Trained {args.steps:,} decisions in {perf_counter() - start:.1f}s")
    evaluate({"Local PPO": policy.choose, **baselines}, args.eval_rounds, args.eval_seed, start_episode)
    if args.wait_curriculum or args.diagnostic_curriculum or args.strong_scouting:
        audit_waits(policy, args.eval_seed, args.eval_rounds, start_episode)
    print("First call on reference scenarios, seed 7")
    for name, scenario in SCENARIOS.items():
        obs = scenario.start(7).observe()
        probs = policy.probabilities(policy.encode(obs))
        print(f"{name:<16} {policy.choose(obs, False).value:<5} " + ", ".join(
            f"{call.value} {prob:.1%}" for call, prob in zip(ACTIONS, probs)
        ))
    if args.replay or args.replay_eval_seed is not None:
        game = (
            start_episode(args.replay_eval_seed, "eval") if args.replay_eval_seed is not None
            else SCENARIOS[args.replay].start(args.seed)
        )
        display(game.frame(), "attackers")
        while game.winner is None:
            call = policy.choose(game.observe(), False)
            if call == Call.HOLD:
                display(game.step(call), "attackers")
            else:
                for frame in play_round(game, committed_caller(call))[1:]:
                    display(frame, "attackers")


if __name__ == "__main__":
    main()
