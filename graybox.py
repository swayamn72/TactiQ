"""An original 3D sightline section for the TactiQ simulator."""

import argparse
from dataclasses import dataclass
from functools import lru_cache

Point = tuple[float, float, float]
EYE_HEIGHT = 1.6


def interpolate(start: Point, end: Point, fraction: float) -> Point:
    return tuple(a + (b - a) * fraction for a, b in zip(start, end))


@dataclass(frozen=True)
class Box:
    low: Point
    high: Point

    def blocks(self, start: Point, end: Point) -> bool:
        """Intersect the finite eye-to-eye segment with the box."""
        near, far = 0.0, 1.0
        for a, b, low, high in zip(start, end, self.low, self.high):
            delta = b - a
            if delta == 0:
                if a < low or a > high:
                    return False
                continue
            enter, leave = sorted(((low - a) / delta, (high - a) / delta))
            near, far = max(near, enter), min(far, leave)
            if near > far:
                return False
        return True


@dataclass(frozen=True)
class Smoke:
    center: Point
    radius: float
    starts: int
    expires: int

    def blocks(self, start: Point, end: Point, tick: int) -> bool:
        return self.starts <= tick < self.expires and obscured_by_smoke(start, end, self.center, self.radius)


@lru_cache(maxsize=8192)
def obscured_by_smoke(start: Point, end: Point, center: Point, radius: float) -> bool:
    direction = tuple(b - a for a, b in zip(start, end))
    length_squared = sum(d * d for d in direction)
    fraction = 0.0
    if length_squared:
        projection = sum((c - a) * d for c, a, d in zip(center, start, direction))
        fraction = max(0.0, min(1.0, projection / length_squared))
    closest = interpolate(start, end, fraction)
    return sum((c - p) ** 2 for c, p in zip(center, closest)) <= radius ** 2


@lru_cache(maxsize=8192)
def obscured_by_walls(start: Point, end: Point, walls: tuple[Box, ...]) -> bool:
    return any(wall.blocks(start, end) for wall in walls)


def eyes(feet: Point) -> Point:
    return feet[0], feet[1], feet[2] + EYE_HEIGHT


@dataclass(frozen=True)
class Section:
    walls: tuple[Box, ...]
    smokes: tuple[Smoke, ...] = ()

    def sightline(self, first: Point, second: Point, tick: int) -> str:
        start, end = eyes(first), eyes(second)
        if obscured_by_walls(start, end, self.walls):
            return "wall"
        if any(smoke.blocks(start, end, tick) for smoke in self.smokes):
            return "smoke"
        return "clear"


# This route rises from a plaza into a raised walk, then reaches the entry.
# The far platform is visible across the gap. There is no movement edge to it.
PLAZA = (-5.0, -4.0, 0.0)
RAMP = (-2.0, -3.0, 0.5)
RAISED_WALK = (0.0, 0.0, 1.2)
ENTRY = (2.0, 0.0, 1.2)
FAR_PLATFORM = (10.0, 0.0, 0.0)
ROUTE = (PLAZA, RAMP, RAISED_WALK, ENTRY)
TICKS_PER_EDGE = 3
ENTRY_TICK = (len(ROUTE) - 1) * TICKS_PER_EDGE
DIVIDER = Box((3.0, -6.0, 0.0), (3.7, -1.2, 4.0))
CROSSWALL = Box((5.0, -1.2, 0.0), (5.5, 1.2, 4.0))
LANE_SMOKE = Smoke((5.0, 0.0, 2.1), 1.5, 0, 10)
SECTIONS = {
    "clear": Section((DIVIDER,)),
    "wall": Section((DIVIDER, CROSSWALL)),
    "smoke": Section((DIVIDER,), (LANE_SMOKE,)),
}


@dataclass(frozen=True)
class Frame:
    tick: int
    scout: Point
    occlusion: str
    last_seen: int | None


def replay(section: Section) -> tuple[Frame, ...]:
    frames = []
    last_seen = None
    for tick in range(ENTRY_TICK + 4):
        leg, progress = divmod(min(tick, ENTRY_TICK), TICKS_PER_EDGE)
        scout = ENTRY if leg == len(ROUTE) - 1 else interpolate(
            ROUTE[leg], ROUTE[leg + 1], progress / TICKS_PER_EDGE
        )
        occlusion = section.sightline(scout, FAR_PLATFORM, tick)
        if occlusion == "clear":
            last_seen = tick
        frames.append(Frame(tick, scout, occlusion, last_seen))
    return tuple(frames)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=SECTIONS)
    parser.add_argument("--view", action="store_true", help="open the local 3D replay window")
    args = parser.parse_args()
    if args.view:
        from graybox_view import show

        show(args.case or "clear")
        return
    for name in (args.case,) if args.case else SECTIONS:
        frames = replay(SECTIONS[name])
        first_sighting = next((frame.tick for frame in frames if frame.last_seen is not None), None)
        print(f"{name}: entry reached at tick {ENTRY_TICK} | first sighting {first_sighting}")
        for frame in frames:
            print(f"  {frame.tick:02}  {frame.occlusion:5}  last seen {frame.last_seen}")


if __name__ == "__main__":
    main()
