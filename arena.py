"""Original 3D geometry and abstract encounters for the optional 5v5 arena."""

from dataclasses import dataclass
from random import Random

from graybox import Box, Point, Section, Smoke, eyes, interpolate

POSITIONS = {
    "Attack Spawn": (0.0, -8.0, 0.0),
    "West": (-6.0, -4.0, 0.0),
    "East": (6.0, -4.0, 0.0),
    "Mid": (0.0, 0.0, 1.2),
    "Courtyard": (-3.0, 3.0, 1.2),
    "A Entry": (-9.0, 0.0, 0.0),
    "B Entry": (9.0, 1.0, 0.0),
    "Defend Spawn": (0.0, 9.0, 0.0),
    "A Site": (-8.0, 8.0, 0.0),
    "B Site": (8.0, 8.0, 0.0),
}
WALLS = (
    Box((-8, 2.1, 0), (-6, 5.2, 4)),
    Box((5.8, 1.0, 0), (7.1, 5.5, 4)),
    Box((-0.9, 4.5, 0), (1.5, 6.5, 3.5)),
    Box((-2.4, -5.3, 0), (2.4, -3, 3.5)),
)
SMOKE_POINTS = {
    "A Site": interpolate(POSITIONS["A Entry"], POSITIONS["A Site"], 0.48),
    "B Site": interpolate(POSITIONS["B Entry"], POSITIONS["B Site"], 0.48),
}


@dataclass(frozen=True)
class Arena:
    walls: tuple[Box, ...] = WALLS
    contact_probability: float = 0.25
    holding_advantage: float = 0.10

    def __post_init__(self) -> None:
        if not 0 <= self.contact_probability <= 1:
            raise ValueError("contact probability must be between 0 and 1")
        if not 0 <= self.holding_advantage <= 0.5:
            raise ValueError("holding advantage must be between 0 and 0.5")

    def section(self, smoke_site: str | None, smoke_until: int) -> Section:
        if smoke_site is None:
            return Section(self.walls)
        smoke = Smoke(eyes(SMOKE_POINTS[smoke_site]), 2.25, smoke_until - 5, smoke_until)
        return Section(self.walls, (smoke,))

    def contest(self, rng: Random, attacker_moved: bool, defender_moved: bool) -> str | None:
        if rng.random() >= self.contact_probability:
            return None
        attacker_odds = 0.5 + self.holding_advantage * (defender_moved - attacker_moved)
        return "defender" if rng.random() < attacker_odds else "attacker"
