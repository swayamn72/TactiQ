"""Load a public mid-round state and sample compatible synthetic defenses."""

import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from random import Random

from arena import Arena, POSITIONS
from map_curriculum import FRESH_LAYOUTS, RESERVED_LAYOUTS
from tactiq import ROUND_TICKS, SITE_ENTRIES, SITES, Round, Sighting

ATTACKERS = tuple(f"A{index}" for index in range(1, 6))
DEFENDERS = tuple(f"D{index}" for index in range(1, 6))
LAYOUTS = RESERVED_LAYOUTS + FRESH_LAYOUTS
PRIORS = ("uniform", "a-leaning", "b-leaning")
RECORDED_CALLS = ("commit-a", "commit-b", "hold", "scout-a", "scout-b")
PRACTICE_FILES = ("late_round.json", "mid_round.json", "b_entry.json")


def sample_layout(
    pool: tuple[tuple[str, ...], ...], rng: Random, prior: str, checked: tuple[str, ...] = (),
) -> tuple[str, ...]:
    if prior == "uniform":
        return rng.choice(pool)
    site = {"a-leaning": SITES[0], "b-leaning": SITES[1]}[prior]
    favored = (SITE_ENTRIES[site],) if site in checked else (site, SITE_ENTRIES[site])
    weights = [2 ** sum(zone in favored for zone in layout) for layout in pool]
    return rng.choices(pool, weights=weights, k=1)[0]


@dataclass(frozen=True)
class AnnotatedSighting:
    player: str
    zone: str
    age_ticks: int


@dataclass(frozen=True)
class AnnotatedCase:
    title: str
    time_left: int
    attackers: dict[str, str]
    spike_carrier: str
    smoke_charges: int
    defenders_alive: int
    sightings: tuple[AnnotatedSighting, ...]
    recorded_call: str | None = None
    recorded_outcome: str | None = None
    source_note: str | None = None
    checked_sites: tuple[str, ...] = ()

    @property
    def start_zone(self) -> str:
        return self.attackers[self.spike_carrier]

    def hypotheses(self) -> tuple[tuple[str, ...], ...]:
        needed = Counter(s.zone for s in self.sightings if s.age_ticks == 0)
        checked = self.visible_sites()
        hidden_count = self.defenders_alive - sum(needed.values())
        compatible = []
        for layout in LAYOUTS:
            positions = Counter(layout.zones)
            if needed - positions:
                continue
            available = sum(count for zone, count in (positions - needed).items() if zone not in checked)
            if available >= hidden_count:
                compatible.append(layout.zones)
        return tuple(compatible)

    def visible_sites(self) -> tuple[str, ...]:
        confirmed = {s.zone for s in self.sightings if s.age_ticks == 0}
        return tuple(site for site in SITES if site in self.checked_sites or site in confirmed)

    def start(self, seed: int, arena: Arena, prior: str = "uniform") -> Round:
        rng = Random(seed)
        visible = self.visible_sites()
        pool = list(sample_layout(self.hypotheses(), rng, prior, visible))
        confirmed = {s.player: s.zone for s in self.sightings if s.age_ticks == 0}
        for zone in confirmed.values():
            pool.remove(zone)
        pool = [zone for zone in pool if zone not in visible]
        unknown = [name for name in DEFENDERS if name not in confirmed]
        count = self.defenders_alive - len(confirmed)
        remaining = dict(zip(rng.sample(unknown, count), rng.sample(pool, count)))
        game = Round(rng.getrandbits(64), "balanced", arena)
        game.tick = ROUND_TICKS - self.time_left
        game.smoke_charges = self.smoke_charges
        for player in game.attackers:
            player.alive = player.name in self.attackers
            if player.alive:
                player.zone = self.attackers[player.name]
            if player.name == self.spike_carrier:
                game.carrier = player
                game.spike_zone = player.zone
        for player in game.defenders:
            zone = confirmed.get(player.name, remaining.get(player.name))
            player.alive = zone is not None
            if zone is not None:
                player.zone = zone
        game.last_seen = {
            s.player: Sighting(s.player, s.zone, game.tick - s.age_ticks) for s in self.sightings
        }
        game.visible_sites = visible
        return game


def whole_number(value, name: str, minimum: int, maximum: int) -> int:
    if type(value) is not int or not minimum <= value <= maximum:
        raise ValueError(f"{name} must be an integer from {minimum} through {maximum}")
    return value


def load_case(path: Path) -> AnnotatedCase:
    return parse_case(json.loads(path.read_text(encoding="utf-8")), path.stem)


def practice_cases() -> tuple[AnnotatedCase, ...]:
    directory = Path(__file__).with_name("examples")
    return tuple(load_case(directory / name) for name in PRACTICE_FILES)


def parse_case(data, default_title: str = "Annotated round") -> AnnotatedCase:
    if not isinstance(data, dict):
        raise ValueError("the scenario must be a JSON object")
    title = data.get("title", default_title)
    if not isinstance(title, str) or not title.strip():
        raise ValueError("title must be nonempty text")
    time_left = whole_number(data.get("time_left"), "time_left", 1, ROUND_TICKS)
    attackers = data.get("attackers")
    if not isinstance(attackers, dict) or not attackers or any(
        name not in ATTACKERS or not isinstance(zone, str) or zone not in POSITIONS
        for name, zone in attackers.items()
    ):
        raise ValueError("attackers must map active IDs A1–A5 to known zones")
    carrier = data.get("spike_carrier")
    if not isinstance(carrier, str) or carrier not in attackers:
        raise ValueError("spike_carrier must be an active attacker ID")
    smokes = whole_number(data.get("smoke_charges", 1), "smoke_charges", 0, 1)
    defenders = whole_number(data.get("defenders_alive", 5), "defenders_alive", 1, 5)
    items = data.get("last_seen", [])
    if not isinstance(items, list):
        raise ValueError("last_seen must be a list of sighting objects")
    sightings = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("each last_seen item must be an object")
        name, zone = item.get("player"), item.get("zone")
        if name not in DEFENDERS or name in sightings:
            raise ValueError("each sighting must have a unique defender ID D1–D5")
        if not isinstance(zone, str) or zone not in POSITIONS:
            raise ValueError("each sighting must use a known zone")
        age = whole_number(item.get("age_ticks"), "age_ticks", 0, ROUND_TICKS - time_left)
        sightings[name] = AnnotatedSighting(name, zone, age)
    recorded_call = data.get("recorded_call")
    if recorded_call is not None and recorded_call not in RECORDED_CALLS:
        raise ValueError("recorded_call must be one of " + ", ".join(RECORDED_CALLS))
    outcome = data.get("recorded_outcome")
    if outcome is not None and outcome not in ("win", "loss"):
        raise ValueError("recorded_outcome must be win or loss")
    source_note = data.get("source_note")
    if source_note is not None and (not isinstance(source_note, str) or not source_note.strip()):
        raise ValueError("source_note must be nonempty text")
    checked = data.get("checked_sites", [])
    if not isinstance(checked, list) or any(site not in SITES for site in checked):
        raise ValueError("checked_sites must list A Site and/or B Site")
    case = AnnotatedCase(
        title.strip(), time_left, attackers, carrier, smokes, defenders, tuple(sightings.values()),
        recorded_call, outcome, source_note, tuple(checked),
    )
    if sum(s.age_ticks == 0 for s in case.sightings) > defenders:
        raise ValueError("confirmed sightings exceed defenders_alive")
    if not case.hypotheses():
        raise ValueError("no synthetic defender layout fits the current sightings")
    return case
