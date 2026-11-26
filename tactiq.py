"""Headless, seeded 5v5 simulator for VALORANT round review experiments."""

import argparse
from dataclasses import dataclass
from enum import Enum
from functools import cache
from heapq import heappop, heappush
from random import Random
from typing import Callable


# Original zone graph. Edge weights are travel times in ticks.
EDGES = (
    ("Attack Spawn", "West", 2), ("Attack Spawn", "East", 2),
    ("West", "A Entry", 2), ("East", "B Entry", 2),
    ("West", "Mid", 3), ("East", "Mid", 2),
    ("Mid", "Courtyard", 2), ("Courtyard", "A Entry", 2),
    ("Courtyard", "Defend Spawn", 3), ("Defend Spawn", "A Site", 2),
    ("Defend Spawn", "B Site", 3), ("A Entry", "A Site", 2),
    ("B Entry", "B Site", 2),
)
SITES = ("A Site", "B Site")
ROUND_TICKS = 36
SPIKE_TICKS = 14
PLANT_TICKS = 2
DEFUSE_TICKS = 3
SETUPS = {
    "balanced": ("A Site", "A Site", "Mid", "B Site", "B Site"),
    "a-heavy": ("A Site", "A Site", "A Site", "Mid", "B Site"),
    "b-heavy": ("A Site", "Mid", "B Site", "B Site", "B Site"),
}
STRATEGIES = ("A", "B", "reactive")
SITE_ENTRIES = {"A Site": "A Entry", "B Site": "B Entry"}


def approach_avoid(target: str) -> tuple[str, ...]:
    if target in SITES:
        other_site = SITES[1] if target == SITES[0] else SITES[0]
        return ("Defend Spawn", other_site)
    return ()


@cache
def next_hop(source: str, target: str, avoid: tuple[str, ...] = ()) -> tuple[str, int]:
    queue = [(0, source, source, 0)]
    visited = set()
    while queue:
        distance, zone, first, duration = heappop(queue)
        if zone == target:
            return first, duration
        if zone in visited:
            continue
        visited.add(zone)
        for left, right, cost in EDGES:
            neighbor = right if zone == left else left if zone == right else None
            if neighbor is not None and neighbor not in visited and neighbor not in avoid:
                hop = (neighbor, cost) if zone == source else (first, duration)
                heappush(queue, (distance + cost, neighbor, *hop))
    raise ValueError(f"No route from {source} to {target}")


class Call(str, Enum):
    A = "A"
    B = "B"
    HOLD = "hold"
    REGROUP = "regroup"
    SMOKE_A = "smoke-a"
    SMOKE_B = "smoke-b"


@dataclass(frozen=True)
class Sighting:
    player: str
    zone: str
    tick: int


@dataclass(frozen=True)
class Observation:
    tick: int
    time_left: int
    teammates: tuple[tuple[str, str | None], ...]
    last_seen: tuple[Sighting, ...]
    spike: str
    spike_ticks_left: int | None
    smoke_charges: int


Caller = Callable[[Observation], Call]


@dataclass
class Player:
    name: str
    zone: str
    alive: bool = True
    next_zone: str | None = None
    progress: int = 0

    def move(self, target: str, avoid: tuple[str, ...] = ()) -> None:
        if self.zone == target:
            self.next_zone, self.progress = None, 0
            return
        hop, duration = next_hop(self.zone, target, avoid)
        if hop != self.next_zone:
            self.next_zone, self.progress = hop, 0
        self.progress += 1
        if self.progress == duration:
            self.zone = hop
            self.next_zone, self.progress = None, 0


@dataclass(frozen=True)
class Frame:
    attackers: Observation
    defenders: tuple[tuple[str, str | None], ...]
    call: Call | None
    events: tuple[str, ...]
    winner: str | None
    reason: str | None


class Round:
    def __init__(self, seed: int, setup: str):
        self.rng = Random(seed)
        self.attackers = [Player(f"A{i}", "Attack Spawn") for i in range(1, 6)]
        self.defenders = [
            Player(f"D{i}", zone) for i, zone in enumerate(SETUPS[setup], 1)
        ]
        self.tick = 0
        self.last_seen: dict[str, Sighting] = {}
        self.carrier: Player | None = self.attackers[0]
        self.spike_zone = "Attack Spawn"
        self.planted_at: int | None = None
        self.retake_started = False
        self.channeler: str | None = None
        self.channel_ticks = 0
        self.smoke_charges = 1
        self.smoked_zone: str | None = None
        self.smoke_until = 0
        self.winner: str | None = None
        self.reason: str | None = None

    @staticmethod
    def positions(players: list[Player]) -> tuple[tuple[str, str | None], ...]:
        return tuple((player.name, player.zone if player.alive else None) for player in players)

    def observe(self) -> Observation:
        spike = f"carried by {self.carrier.name}" if self.carrier else f"dropped at {self.spike_zone}"
        spike_ticks = None
        if self.planted_at is not None:
            spike = f"planted at {self.spike_zone}"
            spike_ticks = max(0, self.planted_at + SPIKE_TICKS - self.tick)
        return Observation(
            self.tick, max(0, ROUND_TICKS - self.tick), self.positions(self.attackers),
            tuple(self.last_seen[name] for name in sorted(self.last_seen)),
            spike, spike_ticks, self.smoke_charges,
        )

    def frame(self, call: Call | None = None, events: tuple[str, ...] = ()) -> Frame:
        return Frame(self.observe(), self.positions(self.defenders), call, events, self.winner, self.reason)

    def finish(self, winner: str, reason: str) -> None:
        self.winner, self.reason = winner, reason

    def step(self, call: Call) -> Frame:
        if self.winner is not None:
            raise RuntimeError("Round has ended")
        self.tick += 1
        events = []
        site = {
            Call.A: SITES[0], Call.B: SITES[1],
            Call.SMOKE_A: SITES[0], Call.SMOKE_B: SITES[1],
        }.get(call)
        if call in (Call.SMOKE_A, Call.SMOKE_B) and self.smoke_charges:
            self.smoke_charges -= 1
            self.smoked_zone, self.smoke_until = site, self.tick + 5
            events.append(f"Smoke used at {site}")
        for player in self.attackers:
            if not player.alive:
                continue
            target = site or ("Mid" if call == Call.REGROUP else player.zone)
            if self.planted_at is not None:
                target = self.spike_zone if call != Call.HOLD else player.zone
            elif self.carrier is None and site:
                target = self.spike_zone
            avoid = approach_avoid(target) if self.planted_at is None and self.carrier else ()
            player.move(target, avoid)
        if self.planted_at is not None:
            defenders = [player for player in self.defenders if player.alive]
            staging = "Defend Spawn"
            self.retake_started |= all(player.zone in (staging, self.spike_zone) for player in defenders)
            for player in defenders:
                if player.zone != self.spike_zone:
                    player.move(self.spike_zone if self.retake_started else staging)
        self.resolve_encounters(events)
        self.update_objective(events)
        return self.frame(call, tuple(events))

    def resolve_encounters(self, events: list[str]) -> None:
        attacker_zones = {player.zone for player in self.attackers if player.alive}
        for player in self.defenders:
            visible = (
                player.zone in attacker_zones
                or SITE_ENTRIES.get(player.zone) in attacker_zones
            )
            if player.alive and visible:
                self.last_seen[player.name] = Sighting(player.name, player.zone, self.tick)
        for zone in sorted(attacker_zones):
            attackers = [p for p in self.attackers if p.alive and p.zone == zone]
            defenders = [p for p in self.defenders if p.alive and p.zone == zone]
            if not defenders:
                continue
            # Abstract game contest. At most one token is removed in a zone per tick.
            smoke = int(zone == self.smoked_zone and self.tick < self.smoke_until)
            chance = (len(attackers) + smoke) / (len(attackers) + smoke + len(defenders))
            losing_side = defenders if self.rng.random() < chance else attackers
            removed = self.rng.choice(losing_side)
            removed.alive = False
            events.append(f"{removed.name} eliminated at {zone}")

    def channel(self, player: Player | None, required: int) -> bool:
        if player is None:
            self.channeler, self.channel_ticks = None, 0
            return False
        if self.channeler != player.name:
            self.channeler, self.channel_ticks = player.name, 0
        self.channel_ticks += 1
        return self.channel_ticks >= required

    def update_objective(self, events: list[str]) -> None:
        attackers = [p for p in self.attackers if p.alive]
        defenders = [p for p in self.defenders if p.alive]
        if self.planted_at is None:
            if self.carrier is not None and not self.carrier.alive:
                self.spike_zone, self.carrier = self.carrier.zone, None
                events.append(f"Spike dropped at {self.spike_zone}")
            if self.carrier is None:
                self.carrier = next((p for p in attackers if p.zone == self.spike_zone), None)
                if self.carrier:
                    events.append(f"{self.carrier.name} recovered the Spike")
            if not attackers:
                self.finish("Defenders", "attackers eliminated before plant")
            elif not defenders:
                self.finish("Attackers", "defenders eliminated")
            else:
                planter = self.carrier
                if planter and (planter.zone not in SITES or any(
                    d.zone == planter.zone for d in defenders
                )):
                    planter = None
                if self.channel(planter, PLANT_TICKS):
                    self.spike_zone, self.carrier = planter.zone, None
                    self.planted_at = self.tick
                    self.channel(None, 0)
                    events.append(f"Spike planted at {self.spike_zone}")
                elif self.tick >= ROUND_TICKS:
                    self.finish("Defenders", "round clock expired")
            return
        if not defenders:
            self.finish("Attackers", "defenders eliminated")
            return
        on_site = [p for p in defenders if p.zone == self.spike_zone]
        defuser = next((p for p in on_site if p.name == self.channeler), None)
        if defuser is None and on_site:
            defuser = on_site[0]
        if any(p.zone == self.spike_zone for p in attackers):
            defuser = None
        if self.tick >= self.planted_at + SPIKE_TICKS:
            self.finish("Attackers", "Spike detonated")
        elif self.channel(defuser, DEFUSE_TICKS):
            self.finish("Defenders", "Spike defused")


def play(seed: int, setup: str, caller: Caller) -> list[Frame]:
    return play_round(Round(seed, setup), caller)


def play_round(game: Round, caller: Caller) -> list[Frame]:
    frames = [game.frame()]
    while game.winner is None:
        frames.append(game.step(caller(frames[-1].attackers)))
    return frames


def scripted_caller(strategy: str) -> Caller:
    def choose(obs: Observation) -> Call:
        if obs.spike_ticks_left is not None:
            return Call.B if obs.spike == "planted at B Site" else Call.A
        seen_at_a = sum(s.zone == "A Site" for s in obs.last_seen)
        go_b = strategy == "B" or (strategy == "reactive" and seen_at_a >= 3)
        entry = "B Entry" if go_b else "A Entry"
        if obs.smoke_charges and any(zone == entry for _, zone in obs.teammates):
            return Call.SMOKE_B if go_b else Call.SMOKE_A
        return Call.B if go_b else Call.A

    return choose


def benchmark(first_seed: int, rounds: int, setup: str | None) -> None:
    print(f"Seeds {first_seed} through {first_seed + rounds - 1}, inclusive")
    print(f"{'Setup':<10} {'Caller':<9} {'Atk wins':>8} {'Plants':>7} {'Avg ticks':>10}")
    for defense in (setup,) if setup else SETUPS:
        for strategy in STRATEGIES:
            caller = scripted_caller(strategy)
            wins = plants = ticks = 0
            for seed in range(first_seed, first_seed + rounds):
                frames = play(seed, defense, caller)
                wins += frames[-1].winner == "Attackers"
                plants += frames[-1].attackers.spike_ticks_left is not None
                ticks += frames[-1].attackers.tick
            print(
                f"{defense:<10} {strategy:<9} {wins:>8} {plants:>7} {ticks / rounds:>10.1f}"
            )


def display(frame: Frame, view: str) -> None:
    obs = frame.attackers
    call = f" | call {frame.call.value}" if frame.call is not None else ""
    clock = (
        f"detonation in {obs.spike_ticks_left}" if obs.spike_ticks_left is not None
        else f"clock {obs.time_left}"
    )
    print(f"Tick {obs.tick:02} | {clock}{call} | Spike {obs.spike} | smoke {obs.smoke_charges}")
    print("  Team: " + ", ".join(f"{name} {zone or 'out'}" for name, zone in obs.teammates))
    if view == "spectator":
        print("  Defense: " + ", ".join(f"{name} {zone or 'out'}" for name, zone in frame.defenders))
        for event in frame.events:
            print(f"  {event}")
    else:
        sightings = ", ".join(f"{s.player} {s.zone} (tick {s.tick})" for s in obs.last_seen)
        print(f"  Last seen: {sightings or 'none'}")
    if frame.winner:
        print(f"{frame.winner} win: {frame.reason}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--setup", choices=SETUPS)
    parser.add_argument("--call", choices=STRATEGIES, default="reactive")
    parser.add_argument("--view", choices=("spectator", "attackers"), default="spectator")
    parser.add_argument("--benchmark", type=int, metavar="ROUNDS", help="rounds per caller and setup")
    args = parser.parse_args()
    if args.benchmark is not None:
        if args.benchmark < 1:
            parser.error("--benchmark must be at least 1")
        benchmark(args.seed, args.benchmark, args.setup)
        return
    for frame in play(args.seed, args.setup or "balanced", scripted_caller(args.call)):
        display(frame, args.view)


if __name__ == "__main__":
    main()
