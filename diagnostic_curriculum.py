"""Scouting curriculum based on the held-out information-value diagnostic."""

from random import Random

from tactiq import Call, Observation, Round
from training_cases import BASELINES, advance
from wait_diagnostic import LAYOUTS, STRONG_LAYOUTS


def diagnostic_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    if split == "eval":
        clock = rng.choice((4, 16, 19))
        age = rng.choice((5, 7))
        layouts = LAYOUTS
    else:
        clock = rng.choice((4, 4, 17, 18, 20, 21))
        age = rng.choice((4, 6))
        layouts = LAYOUTS if clock == 4 else LAYOUTS[:2]
    return rng.choice(layouts).start(rng.getrandbits(64), clock, 3, age)


def revealed_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    game = rng.choice(LAYOUTS).start(
        rng.getrandbits(64), rng.choice((17, 18, 20, 21)), 3
    )
    advance(game, Call.HOLD)
    return game


def scouting_script(obs: Observation, waited: bool) -> Call:
    if waited:
        count = sum(s.zone == "A Site" and s.tick == obs.tick for s in obs.last_seen)
        return Call.A if count >= 4 else Call.B
    return Call.HOLD if obs.time_left >= 16 else Call.A


DIAGNOSTIC_BASELINES = {
    **BASELINES,
    "Clock only": lambda obs, waited: Call.B if obs.time_left >= 16 else Call.A,
    "Scout if time": scouting_script,
}


def strong_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    if split == "eval":
        clock = rng.choice((4, 17, 19))
        layouts = STRONG_LAYOUTS
        age = rng.choice((5, 7))
    else:
        clock = rng.choice((4, 4, 16, 18, 20, 21))
        layouts = STRONG_LAYOUTS[:2]
        age = rng.choice((4, 6))
    if clock == 4:
        layouts = LAYOUTS
    return rng.choice(layouts).start(rng.getrandbits(64), clock, 3, age)


def strong_revealed_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    game = rng.choice(STRONG_LAYOUTS[:2]).start(rng.getrandbits(64), rng.choice((16, 18, 20)), 3)
    advance(game, Call.HOLD)
    return game


def strong_scouting_script(obs: Observation, waited: bool) -> Call:
    if waited:
        seen = any(s.zone == "A Site" and s.tick == obs.tick for s in obs.last_seen)
        return Call.A if seen else Call.B
    return Call.HOLD if obs.time_left >= 16 else Call.A
