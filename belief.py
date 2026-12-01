"""Posterior over the hidden defender layout from the attacking team's observations.

The candidate layouts are the broad curriculum's ten layouts with a uniform
prior. For each candidate the filter keeps a "shadow" round: a copy of the
public starting state with the defenders placed in that layout, a fixed
random seed, and contacts disabled. Each shadow is stepped with the
attackers' actual calls, and attacker eliminations are copied from the
observation. Under `approach-range` defender movement before the plant is
deterministic given the layout and the attacker trajectory, so each shadow
predicts which defender zones the attackers should see on every tick.

Likelihood per tick, using zone multisets only (defender names follow the
layout order and would leak it):

- an observed defender zone the shadow does not predict: factor `extra`
- a predicted visible defender that was not observed (it may have died or
  been missed): factor `missing` each

The shadows never read the real round's defender state or random stream.
"""

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, field, replace
from random import Random

from map_curriculum import BROAD_LAYOUTS
from tactiq import Call, Observation, Round

LAYOUTS = tuple(tuple(layout.zones) for layout in BROAD_LAYOUTS)
LAYOUT_KEYS = tuple(tuple(sorted(zones)) for zones in LAYOUTS)


def current_zones(obs: Observation) -> Counter:
    return Counter(sighting.zone for sighting in obs.last_seen if sighting.tick == obs.tick)


def public_shadow(game: Round, zones: tuple[str, ...]) -> Round:
    """Copy the public start, replace every hidden field, and disable contacts."""
    shadow = deepcopy(game)
    shadow.rng = Random(0)
    shadow.arena = replace(game.arena, contact_probability=0.0)
    for defender, zone in zip(shadow.defenders, zones):
        defender.zone, defender.alive, defender.next_zone, defender.progress = zone, True, None, 0
    shadow.rotation_site = shadow.rotate_at = None
    return shadow


@dataclass
class LayoutBelief:
    shadows: list[Round]
    weights: list[float]
    missing: float = 0.1
    extra: float = 0.01
    history: list[float] = field(default_factory=list)

    @classmethod
    def start(cls, game: Round, missing: float = 0.1, extra: float = 0.01) -> "LayoutBelief":
        if any(sighting.tick == game.tick for sighting in game.last_seen.values()):
            raise ValueError("start the belief before any current sighting")
        shadows = [public_shadow(game, zones) for zones in LAYOUTS]
        return cls(shadows, [1.0] * len(LAYOUTS), missing, extra)

    def update(self, call: Call, obs: Observation) -> None:
        """Advance every shadow with the attackers' call and weigh it against the new observation."""
        alive = {name for name, zone in obs.teammates if zone is not None}
        observed = current_zones(obs)
        for index, shadow in enumerate(self.shadows):
            if shadow.winner is not None or self.weights[index] == 0:
                continue
            shadow.step(call)
            for player in shadow.attackers:
                if player.alive and player.name not in alive:
                    player.alive = False
            predicted = Counter(
                s.zone for s in shadow.last_seen.values() if s.tick == shadow.tick
            )
            extra = sum((observed - predicted).values())
            missing = sum((predicted - observed).values())
            self.weights[index] *= (self.extra ** extra) * (self.missing ** missing)

    def posterior(self) -> tuple[float, ...]:
        total = sum(self.weights)
        if total <= 0:
            return tuple(1 / len(self.weights) for _ in self.weights)
        return tuple(weight / total for weight in self.weights)

    def by_key(self) -> dict[tuple[str, ...], float]:
        result: dict[tuple[str, ...], float] = {}
        for key, p in zip(LAYOUT_KEYS, self.posterior()):
            result[key] = result.get(key, 0.0) + p
        return result
