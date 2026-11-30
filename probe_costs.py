"""Decompose the cost of a synthetic scout probe on matched rounds."""

import argparse
from dataclasses import dataclass, replace
from itertools import product
from random import Random
from statistics import mean

from arena import Arena
from map_curriculum import start_map_round
from probe_benchmark import LAYOUTS, scout_until_report
from scenarios import travel_ticks
from tactiq import ROUND_TICKS, SITES, Call, Round, approach_avoid, next_hop
from wait_diagnostic import Layout, Outcome, finish

ORDERS = {
    Call.A: (Call.SOLO_B, Call.SPLIT_B),
    Call.B: (Call.SOLO_A, Call.SPLIT_A),
}


@dataclass(frozen=True)
class BeforeCommit:
    attackers: int
    defenders: int
    carrier_zone: str | None
    carrier_travel: int | None


@dataclass(frozen=True)
class Trial:
    ticks: int
    immediate: Outcome
    clock_only: Outcome
    hold: Outcome
    scout: Outcome
    before_hold_commit: BeforeCommit
    before_scout_commit: BeforeCommit
    protected: Outcome | None = None


def snapshot(game: Round, site: Call) -> BeforeCommit:
    carrier = game.carrier
    zone = carrier.zone if carrier is not None and carrier.alive else None
    destination = SITES[0 if site == Call.A else 1]
    travel = None
    if zone is not None:
        hop, _ = next_hop(zone, destination, approach_avoid(destination))
        travel = travel_ticks(zone, destination)
        if carrier.next_zone == hop:
            travel -= carrier.progress
    return BeforeCommit(
        sum(player.alive for player in game.attackers),
        sum(player.alive for player in game.defenders),
        zone, travel,
    )


def trial(
    layout: Layout, seed: int, origin: str, clock: int, order: Call, site: Call,
    arena: Arena | None = None, no_removals_control: bool = False,
) -> Trial:
    if no_removals_control and arena is None:
        raise ValueError("the no-removals control requires the 3D arena")

    def start(geometry=arena):
        game = start_map_round(layout, seed, clock, origin, 7)
        game.arena = geometry
        return game

    def finish_commit(game: Round) -> Outcome:
        if no_removals_control:
            game.rng = Random(seed ^ 0xC0FFEE)
        return finish(game, site)

    game = start()
    start_tick = game.tick
    scout_until_report(game, order, origin)
    ticks = game.tick - start_tick
    before_scout_commit = snapshot(game, site)
    scouted = finish_commit(game)

    game = start()
    for _ in range(ticks):
        if game.winner is not None:
            break
        game.step(Call.HOLD)
    before_hold_commit = snapshot(game, site)
    held = finish_commit(game)

    game = start()
    game.tick += ticks
    if game.tick >= ROUND_TICKS:
        game.finish("Defenders", "round clock expired")
    clock_only = finish_commit(game)
    immediate = finish_commit(start())
    protected = None
    if no_removals_control:
        assert arena is not None
        game = start(replace(arena, contact_probability=0.0))
        for _ in range(ticks):
            if game.winner is not None:
                break
            game.step(order)
        game.arena = arena
        protected = finish_commit(game)
    return Trial(ticks, immediate, clock_only, held, scouted, before_hold_commit, before_scout_commit, protected)


def report(
    origin: str, clock: int, site: Call, seed: int, rounds: int,
    arena: Arena | None = None, no_removals_control: bool = False,
) -> None:
    for order in ORDERS[site]:
        matched = [
            trial(layout, run_seed, origin, clock, order, site, arena, no_removals_control)
            for run_seed, layout in product(range(seed, seed + rounds), LAYOUTS)
        ]
        immediate = mean(item.immediate.win for item in matched)
        clock_only = mean(item.clock_only.win for item in matched)
        held = mean(item.hold.win for item in matched)
        scouted = mean(item.scout.win for item in matched)
        attacker_delta = mean(
            item.before_scout_commit.attackers - item.before_hold_commit.attackers
            for item in matched
        )
        defender_delta = mean(
            item.before_scout_commit.defenders - item.before_hold_commit.defenders
            for item in matched
        )
        distance_deltas = [
            item.before_scout_commit.carrier_travel - item.before_hold_commit.carrier_travel
            for item in matched
            if item.before_scout_commit.carrier_travel is not None
            and item.before_hold_commit.carrier_travel is not None
        ]
        clock_timeouts = sum(item.immediate.plant and item.clock_only.timeout for item in matched)
        movement_timeouts = sum(item.hold.plant and item.scout.timeout for item in matched)
        rescued_plants = sum(item.hold.timeout and item.scout.plant for item in matched)
        dropped = sum(
            item.before_hold_commit.carrier_zone is not None
            and item.before_scout_commit.carrier_zone is None
            for item in matched
        )
        distance = f"{mean(distance_deltas):+.1f}" if distance_deltas else "n/a"
        print(
            f"{origin}, {clock} ticks, {order.value}, commit {site.value}\n"
            f"  Wins immediate {immediate:.1%} | clock only {clock_only:.1%} | "
            f"hold {held:.1%} | scout {scouted:.1%}\n"
            f"  Mean probe {mean(item.ticks for item in matched):.1f} ticks | "
            f"clock cost {(clock_only - immediate) * 100:+.1f} pp | "
            f"hold vs clock only {(held - clock_only) * 100:+.1f} pp | "
            f"scout vs hold {(scouted - held) * 100:+.1f} pp\n"
            f"  Scout vs hold before commit | attackers {attacker_delta:+.2f} | "
            f"defenders {defender_delta:+.2f} | carrier travel {distance} ticks "
            f"({len(distance_deltas)} paired carriers) | extra Spikes on ground at decision {dropped}\n"
            f"  Immediate plants timed out by clock only {clock_timeouts} | "
            f"hold plants timed out by scout {movement_timeouts} | "
            f"hold timeouts turned into scout plants {rescued_plants}",
            flush=True,
        )
        if no_removals_control:
            protected = mean(item.protected.win for item in matched if item.protected is not None)
            print(f"  Scout with pre-commit removals suppressed {protected:.1%} "
                  f"({100 * (protected - scouted):+.1f} pp vs normal scout)", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=300, help="seeds per layout per comparison")
    parser.add_argument("--seed", type=int, default=80_000_000)
    parser.add_argument("--site", choices=("A", "B"), default="A")
    parser.add_argument("--origin", choices=("Mid", "Attack Spawn"))
    parser.add_argument("--clock", type=int, choices=(8, 15, 22))
    parser.add_argument("--geometry", action="store_true", help="use the 3D arena")
    parser.add_argument("--no-removals-control", action="store_true", help="add an offline 3D counterfactual")
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    if args.no_removals_control and not args.geometry:
        parser.error("--no-removals-control requires --geometry")
    arena = Arena() if args.geometry else None
    print(f"{args.rounds * len(LAYOUTS)} matched rounds per comparison", flush=True)
    origins = (args.origin,) if args.origin else ("Mid", "Attack Spawn")
    clocks = (args.clock,) if args.clock else (8, 15, 22)
    for origin, clock in product(origins, clocks):
        report(origin, clock, Call(args.site), args.seed, args.rounds, arena, args.no_removals_control)


if __name__ == "__main__":
    main()
