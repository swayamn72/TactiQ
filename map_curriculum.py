"""Varied starting zones and site-symmetric PPO observations."""

from dataclasses import replace
from random import Random

from arena import Arena
from scenarios import travel_ticks
from tactiq import PLANT_TICKS, ROUND_TICKS, SITE_ENTRIES, SITES, Call, Observation, Round
from training_cases import advance
from wait_diagnostic import Layout, STRONG_LAYOUTS

TRAIN_LAYOUTS = STRONG_LAYOUTS[:2] + (
    Layout("A and B approach", ("A Site",) * 2 + ("B Entry",) * 2 + ("Mid",)),
    Layout("B and A approach", ("B Site",) * 2 + ("A Entry",) * 2 + ("Mid",)),
)
RESERVED_LAYOUTS = (
    Layout("A and courtyard", ("A Site",) * 2 + ("Courtyard",) * 2 + ("B Site",)),
    Layout("B and east", ("B Site",) * 2 + ("East",) * 2 + ("A Site",)),
)
FRESH_LAYOUTS = (
    Layout("A split defense", ("A Site", "A Site", "B Site", "West", "Defend Spawn")),
    Layout("B split defense", ("B Site", "B Site", "A Site", "East", "Mid")),
    Layout("Both entries", ("A Entry", "B Entry", "A Site", "B Site", "Defend Spawn")),
)
BROAD_LAYOUTS = TRAIN_LAYOUTS + (
    Layout("A covered", ("A Site", "A Site", "A Site", "West", "Mid")),
    Layout("B covered", ("B Site", "B Site", "B Site", "East", "Mid")),
    Layout("Sites and spawn", ("A Site", "A Site", "B Site", "B Site", "Defend Spawn")),
    Layout("Approaches and Mid", ("A Entry", "B Entry", "Mid", "Mid", "Defend Spawn")),
    Layout("A and East", ("A Site", "A Site", "East", "East", "B Site")),
    Layout("B and courtyard", ("B Site", "B Site", "Courtyard", "Courtyard", "A Site")),
)
GEOMETRY_ARENA = Arena()


def travel_caller(obs: Observation, waited: bool) -> Call:
    carrier = next((zone for name, zone in obs.teammates if obs.spike == f"carried by {name}"), None)
    if carrier is None:
        return Call.A
    return min(((Call.A, SITES[0]), (Call.B, SITES[1])), key=lambda item: travel_ticks(carrier, item[1]))[0]


def start_map_round(layout: Layout, seed: int, clock: int, entry: str, age: int) -> Round:
    game = layout.start(seed, clock, 3, age, entry)
    nearest = min(SITES, key=lambda site: travel_ticks(entry, site))
    game.last_seen = {name: replace(sight, zone=nearest) for name, sight in game.last_seen.items()}
    return game


def map_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    if split == "train":
        entries = ("A Entry", "B Entry", "West", "Courtyard", "East", "Mid")
        clocks, ages, layouts = (4, 7, 13, 16, 20, 23), (4, 6, 8), TRAIN_LAYOUTS
    else:
        entries = ("East", "Mid", "Attack Spawn")
        clocks, ages, layouts = (6, 15, 22), (5, 7), RESERVED_LAYOUTS
    return start_map_round(
        rng.choice(layouts), rng.getrandbits(64), rng.choice(clocks), rng.choice(entries),
        rng.choice(ages),
    )


def map_warmup(seed: int, split: str) -> Round:
    rng = Random(seed)
    game = start_map_round(
        rng.choice(TRAIN_LAYOUTS), rng.getrandbits(64), rng.choice((16, 20, 23)),
        rng.choice(tuple(SITE_ENTRIES.values())), 6,
    )
    advance(game, Call.HOLD)
    return game


def broad_episode(seed: int, split: str) -> Round:
    rng = Random(seed)
    if split == "train":
        entries = ("Attack Spawn", "A Entry", "B Entry", "West", "Courtyard", "East", "Mid")
        layouts, clocks, ages = BROAD_LAYOUTS, (4, 7, 13, 16, 20, 23), (4, 6, 8)
    else:
        entries = ("Attack Spawn", "Mid", "West", "B Entry")
        layouts, clocks, ages = FRESH_LAYOUTS, (8, 14, 21), (5, 7)
    return start_map_round(
        rng.choice(layouts), rng.getrandbits(64), rng.choice(clocks), rng.choice(entries), rng.choice(ages)
    )


def geometry_episode(seed: int, split: str) -> Round:
    game = broad_episode(seed, split)
    game.arena = GEOMETRY_ARENA
    return game


def site_features(obs: Observation) -> tuple[float, ...]:
    carrier = next(
        (zone for name, zone in obs.teammates if obs.spike == f"carried by {name}"), None,
    )
    positions = {zone for _, zone in obs.teammates if zone is not None}
    result = [1.0, obs.time_left / ROUND_TICKS, obs.smoke_charges]
    for site in SITES:
        distance = travel_ticks(carrier, site) if carrier else ROUND_TICKS
        slack = obs.time_left - distance - PLANT_TICKS + 1
        ages = [obs.tick - s.tick for s in obs.last_seen if s.zone == site]
        current = sum(age == 0 for age in ages)
        visible = site in obs.visible_sites
        in_view_after_hold = site in positions or SITE_ENTRIES[site] in positions
        result.extend((
            distance / ROUND_TICKS, max(-1.0, min(1.0, slack / 15)),
            float(slack >= 0), float(slack >= 4),
            float(in_view_after_hold), float(visible),
            float(in_view_after_hold and not visible and slack >= 4),
            float(visible and current == 0), current / 5, float(current >= 3),
            sum(age > 0 for age in ages) / 5, min(ages, default=ROUND_TICKS) / ROUND_TICKS,
        ))
    return tuple(result)
