"""Paired synthetic scenarios for testing the value of one fresh sighting."""

import argparse
from dataclasses import replace
from random import Random

from scenarios import Scenario, travel_ticks
from tactiq import PLANT_TICKS, Call, Observation, Round
from training_cases import BASELINES, evaluate

SETUPS = ("balanced", "b-heavy")
WAIT_CASES = {
    "time-to-scout": Scenario(17, 6, SETUPS),
    "plant-deadline": Scenario(4, 6, SETUPS),
}


def wait_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    clocks = (3, 4, 15, 17, 20) if split == "train" else (4, 16, 19)
    ages = (4, 6) if split == "train" else (5, 7)
    return Scenario(rng.choice(clocks), rng.choice(ages), SETUPS).start(rng.getrandbits(64))


def revealed_call(obs: Observation) -> Call:
    recent_a = sum(s.zone == "A Site" and s.tick == obs.tick for s in obs.last_seen)
    return Call.B if recent_a == 2 else Call.A


def wait_for_sighting(obs: Observation, waited: bool) -> Call:
    return revealed_call(obs) if waited else Call.HOLD


def deadline_aware(obs: Observation, waited: bool) -> Call:
    if waited:
        return revealed_call(obs)
    budget = travel_ticks("A Entry", "B Site") + PLANT_TICKS
    return Call.HOLD if obs.time_left > budget else Call.A


WAIT_BASELINES = {
    **BASELINES,
    "Always scout": wait_for_sighting,
    "Scout if time": deadline_aware,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=500)
    parser.add_argument("--seed", type=int, default=30_000_000)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    for name, case in WAIT_CASES.items():
        for setup in SETUPS:
            variant = replace(case, setups=(setup,))
            print(f"\n{name} / {setup}")
            evaluate(
                WAIT_BASELINES, args.rounds, args.seed,
                start=lambda seed, split: variant.start(seed),
            )


if __name__ == "__main__":
    main()
