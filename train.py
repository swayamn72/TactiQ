"""Train and evaluate a CPU PPO caller on synthetic 5v5 rounds."""

import argparse
from pathlib import Path
from time import perf_counter

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_checker import check_env

from tactiq import EDGES, ROUND_TICKS, SPIKE_TICKS, Observation
from training_cases import ACTIONS, BASELINES, advance, episode, evaluate

ZONES = tuple(sorted({zone for left, right, _ in EDGES for zone in (left, right)}))


def encode(obs: Observation) -> np.ndarray:
    features = [
        obs.time_left / ROUND_TICKS,
        (obs.spike_ticks_left or 0) / SPIKE_TICKS,
        obs.smoke_charges,
    ]
    for name, zone in obs.teammates:
        features.extend(float(zone == candidate) for candidate in ZONES)
        features.append(float(obs.spike == f"carried by {name}"))
    sightings = {s.player: s for s in obs.last_seen}
    for index in range(1, 6):
        sight = sightings.get(f"D{index}")
        features.extend(float(sight is not None and sight.zone == zone) for zone in ZONES)
        features.append(min(1, (obs.tick - sight.tick) / ROUND_TICKS) if sight else 1)
    return np.asarray(features, dtype=np.float32)


class IglEnv(gym.Env):
    def __init__(self):
        self.action_space = gym.spaces.Discrete(len(ACTIONS))
        self.observation_space = gym.spaces.Box(
            low=0, high=1, shape=(len(encode(episode(0, "train").observe())),), dtype=np.float32
        )

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.game = episode(int(self.np_random.integers(0, 2**63)), "train")
        return encode(self.game.observe()), {}

    def step(self, action):
        obs = advance(self.game, ACTIONS[action])
        done = self.game.winner is not None
        reward = float(self.game.winner == "Attackers") * 2 - 1 if done else 0.0
        return encode(obs), reward, done, False, {}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=20_000)
    parser.add_argument("--eval-rounds", type=int, default=400)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--output", type=Path, default=Path("tactiq-ppo.zip"))
    args = parser.parse_args()
    if args.steps < 1 or args.eval_rounds < 1:
        parser.error("--steps and --eval-rounds must be positive")
    env = IglEnv()
    check_env(env)
    model = PPO("MlpPolicy", env, device="cpu", seed=args.seed, n_steps=512)
    start = perf_counter()
    model.learn(total_timesteps=args.steps)
    model.save(args.output)
    print(f"Trained {model.num_timesteps:,} decisions in {perf_counter() - start:.1f}s")
    def predict(obs, waited):
        action, _ = model.predict(encode(obs), deterministic=True)
        return ACTIONS[int(action)]

    evaluate({"PPO": predict, **BASELINES}, args.eval_rounds)


if __name__ == "__main__":
    main()
