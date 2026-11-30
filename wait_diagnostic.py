"""Measure the benefit of a fresh sighting and the cost of waiting for it."""

import argparse
from collections import Counter
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

from scenarios import Scenario
from tactiq import Call, Round
from training_cases import advance

SITES = (Call.A, Call.B)


@dataclass(frozen=True)
class Layout:
    name: str
    zones: tuple[str, ...]

    def start(
        self, seed: int, clock: int, survivors: int, sighting_age: int = 6,
        entry: str = "A Entry",
    ) -> Round:
        game = Scenario(clock, sighting_age, ("balanced",), entry).start(seed)
        for player in game.attackers[survivors:]:
            player.alive = False
        for defender, zone in zip(game.defenders, self.zones):
            defender.zone = zone
        return game


LAYOUTS = (
    Layout("A stack", ("A Site",) * 4 + ("B Site",)),
    Layout("Balanced", ("A Site",) * 2 + ("B Site",) * 2 + ("Mid",)),
    Layout("B plus Mid", ("B Site",) * 3 + ("Mid",) * 2),
    Layout("B stack", ("A Site",) + ("B Site",) * 4),
)
STRONG_LAYOUTS = (
    Layout("A and spawn", ("A Site",) * 3 + ("Defend Spawn",) * 2),
    Layout("B and spawn", ("B Site",) * 3 + ("Defend Spawn",) * 2),
    Layout("A and Mid", ("A Site",) * 3 + ("Mid", "Defend Spawn")),
    Layout("B and Mid", ("B Site",) * 2 + ("Mid",) * 2 + ("Defend Spawn",)),
)


@dataclass(frozen=True)
class Outcome:
    win: bool
    plant: bool
    timeout: bool


@dataclass(frozen=True)
class Trial:
    layout: str
    sighting: int
    immediate: dict[Call, Outcome]
    delayed: dict[Call, Outcome]


def trial(layout: Layout, seed: int, clock: int, survivors: int) -> Trial:
    immediate = {}
    delayed = {}
    for call in SITES:
        game = layout.start(seed, clock, survivors)
        immediate[call] = finish(game, call)
        game = layout.start(seed, clock, survivors)
        obs = advance(game, Call.HOLD)
        delayed[call] = finish(game, call)
    sighting = sum(s.zone == "A Site" and s.tick == obs.tick for s in obs.last_seen)
    return Trial(layout.name, sighting, immediate, delayed)


def finish(game: Round, call: Call) -> Outcome:
    if game.winner is None:
        advance(game, call)
    return Outcome(
        game.winner == "Attackers", game.planted_at is not None,
        game.reason == "round clock expired",
    )


def trials(
    first_seed: int, rounds: int, clock: int, survivors: int, layouts: tuple[Layout, ...],
) -> Iterator[Trial]:
    for seed in range(first_seed, first_seed + rounds):
        for layout in layouts:
            yield trial(layout, seed, clock, survivors)


def calibrate(samples: Iterable[Trial]) -> tuple[Call, dict[int, Call]]:
    immediate = Counter()
    by_sighting = Counter()
    for sample in samples:
        for call in SITES:
            immediate[call] += sample.immediate[call].win
            by_sighting[sample.sighting, call] += sample.delayed[call].win
    fixed = max(SITES, key=immediate.__getitem__)
    informed = {
        sighting: max(SITES, key=lambda call: by_sighting[sighting, call])
        for sighting, _ in by_sighting
    }
    return fixed, informed


def report(clock: int, survivors: int, rounds: int, seed: int, layouts: tuple[Layout, ...]) -> None:
    fixed, informed = calibrate(trials(seed, rounds, clock, survivors, layouts))
    by_layout = {layout.name: Counter() for layout in layouts}
    costs = Counter()
    for sample in trials(seed + rounds, rounds, clock, survivors, layouts):
        call = informed.get(sample.sighting, fixed)
        row = by_layout[sample.layout]
        for site in SITES:
            row[site.value] += sample.immediate[site].win
            costs[site] += sample.immediate[site].plant and sample.delayed[site].timeout
        row["instant"] += sample.immediate[call].win
        row["wait"] += sample.delayed[call].win
        costs["informed"] += sample.immediate[call].plant and sample.delayed[call].timeout

    print(f"\n{clock} ticks left / {survivors} attackers alive")
    print("Calibrated call after sighting: " + ", ".join(
        f"{count} seen -> {call.value}" for count, call in sorted(informed.items())
    ))
    print(f"{'Defender layout':<16} {'Commit A':>9} {'Commit B':>9} {'Instant info':>13} {'Wait':>8}")
    overall = Counter()
    for name, row in by_layout.items():
        print(
            f"{name:<16} {row['A'] / rounds:>9.1%} {row['B'] / rounds:>9.1%} "
            f"{row['instant'] / rounds:>13.1%} {row['wait'] / rounds:>8.1%}"
        )
        overall.update(row)
    total = rounds * len(layouts)
    fixed_rate = overall[fixed.value] / total
    info_rate = overall["instant"] / total
    wait_rate = overall["wait"] / total
    print(f"Fixed {fixed.value}: {fixed_rate:.1%} | instant information: {info_rate:.1%} | wait: {wait_rate:.1%}")
    print(f"Information gain: {(info_rate - fixed_rate) * 100:+.1f} pp")
    print(f"Cost of delay: {(info_rate - wait_rate) * 100:+.1f} pp")
    print(
        "Plants turned into timeouts by one tick of waiting: "
        f"A={costs[Call.A]}, B={costs[Call.B]}, informed call={costs['informed']} "
        f"(each out of {total})"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=400, help="seeds per layout in each split")
    parser.add_argument("--seed", type=int, default=50_000_000)
    parser.add_argument("--attackers", type=int, choices=(3, 4, 5), default=3)
    parser.add_argument("--strong-scouting", action="store_true", help="use the high-signal layouts")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(f"Calibration starts at seed {args.seed}, evaluation at {args.seed + args.rounds}.")
    if args.strong_scouting:
        report(17, args.attackers, args.rounds, args.seed, STRONG_LAYOUTS)
    else:
        report(16, args.attackers, args.rounds, args.seed, LAYOUTS)
    report(4, args.attackers, args.rounds, args.seed, LAYOUTS)


if __name__ == "__main__":
    main()
