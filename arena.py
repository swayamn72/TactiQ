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
    # Rules v2. The defaults reproduce v1 exactly; see rules.py.
    crossfire_bonus: float = 0.0
    crossfire_cap: float = 0.0
    rotate_threshold: int = 0
    rotate_delay: int = 2
    site_anchors: int = 1
    # "anywhere": any two sighted attackers trigger a rotation.
    # "approach": only attackers sighted at a site entry or on a site count.
    rotate_trigger: str = "anywhere"
    # Maximum eye-to-eye distance for a sighting; None means unlimited (v1).
    sight_range: float | None = None

    def __post_init__(self) -> None:
        if not 0 <= self.contact_probability <= 1:
            raise ValueError("contact probability must be between 0 and 1")
        if not 0 <= self.holding_advantage <= 0.5:
            raise ValueError("holding advantage must be between 0 and 0.5")
        if not 0 <= self.crossfire_bonus <= 0.25 or not 0 <= self.crossfire_cap <= 0.4:
            raise ValueError("crossfire bonus must be in [0, 0.25] and its cap in [0, 0.4]")
        if self.rotate_threshold < 0 or self.rotate_delay < 0 or not 0 <= self.site_anchors <= 3:
            raise ValueError("rotation threshold and delay must be non-negative and anchors in [0, 3]")
        if self.rotate_trigger not in ("anywhere", "approach"):
            raise ValueError("rotate trigger must be 'anywhere' or 'approach'")
        if self.sight_range is not None and self.sight_range <= 0:
            raise ValueError("sight range must be positive")

    @property
    def rotations(self) -> bool:
        return self.rotate_threshold > 0

    def section(self, smoke_site: str | None, smoke_until: int) -> Section:
        if smoke_site is None:
            return Section(self.walls)
        smoke = Smoke(eyes(SMOKE_POINTS[smoke_site]), 2.25, smoke_until - 5, smoke_until)
        return Section(self.walls, (smoke,))

    def sees(self, section: Section, first: Point, second: Point, tick: int) -> bool:
        if self.sight_range is not None:
            distance = sum((a - b) ** 2 for a, b in zip(first, second)) ** 0.5
            if distance > self.sight_range:
                return False
        return section.sightline(first, second, tick) == "clear"

    def contest(
        self, rng: Random, attacker_moved: bool, defender_moved: bool,
        attacker_support: int = 0, defender_support: int = 0,
    ) -> str | None:
        """Resolve one matched pair. Support counts other teammates with a clear line to the opponent."""
        if rng.random() >= self.contact_probability:
            return None
        attacker_odds = 0.5 + self.holding_advantage * (defender_moved - attacker_moved)
        if self.crossfire_bonus:
            shift = self.crossfire_bonus * (attacker_support - defender_support)
            attacker_odds += max(-self.crossfire_cap, min(self.crossfire_cap, shift))
            attacker_odds = max(0.05, min(0.95, attacker_odds))
        return "defender" if rng.random() < attacker_odds else "attacker"
