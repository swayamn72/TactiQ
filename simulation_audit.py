"""Reproduce the synthetic simulation acceptance checks and sensitivity sweep."""

import argparse
import json
from collections import Counter
from itertools import product

from arena import Arena
from review_scenario import PRIORS, practice_cases
from round_review import BRANCHES, paired_p_value, review
from rules import RULES, arena_for
from tactiq import ROUND_TICKS, SETUPS, SPIKE_TICKS, play, scripted_caller


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify_replay(frames) -> None:
    first, final = frames[0].attackers, frames[-1]
    require(final.winner in ("Attackers", "Defenders") and final.reason, "round lacks a terminal outcome")
    require(final.attackers.tick <= ROUND_TICKS + SPIKE_TICKS, "round ran beyond its deadline")
    active = None
    last_smoke = first.smoke_charges
    for index, frame in enumerate(frames):
        obs = frame.attackers
        require(frame.geometry is not None, "geometry missing")
        require(obs.tick == first.tick + index, "nonconsecutive replay ticks")
        require(obs.time_left == max(0, ROUND_TICKS - obs.tick), "pre-plant clock mismatch")
        require(index == len(frames) - 1 or frame.winner is None, "frames after round end")
        require(0 <= obs.smoke_charges <= last_smoke, "smoke charge increased")
        last_smoke = obs.smoke_charges

        current = {name for name, zone in obs.teammates + frame.defenders if zone is not None}
        require(active is None or current <= active, "eliminated token reappeared")
        active = current
        require({name for name, _ in frame.geometry.positions} == current, "geometry and active tokens disagree")
        require(all(s.tick <= obs.tick for s in obs.last_seen), "future sighting exposed")
        public = {name for name, _ in frame.visible_positions("attackers")}
        require(public == current & (frame.visible_defenders() | {
            name for name, _ in obs.teammates
        }), "attacker replay leaks or drops positions")
        if obs.spike.startswith("carried by "):
            require(obs.spike.removeprefix("carried by ") in active, "Spike carrier eliminated")


def audit_block(case, arena: Arena, prior: str, first_seed: int, rounds: int) -> dict:
    wins = Counter()
    plants = Counter()
    timeouts = Counter()
    outcomes = {name: [] for name in BRANCHES}
    public_observation = case.start(first_seed, arena, prior).observe()
    for seed in range(first_seed, first_seed + rounds):
        initial = case.start(seed, arena, prior).frame()
        require(initial.attackers == public_observation, "hidden-layout sample changed the briefing")
        for name, call in BRANCHES.items():
            frames = review(case.start(seed, arena, prior), call)
            require(initial == frames[0], "branches disagree about the initial state")
            verify_replay(frames)
            if seed == first_seed:
                require(frames == review(case.start(seed, arena, prior), call), "seeded replay changed")
            final = frames[-1]
            win = final.winner == "Attackers"
            outcomes[name].append(win)
            wins[name] += win
            plants[name] += final.attackers.spike_ticks_left is not None
            timeouts[name] += final.reason == "round clock expired"
    ordered = sorted(BRANCHES, key=wins.__getitem__, reverse=True)
    winner, runner_up = ordered[:2]
    paired = tuple(zip(outcomes[winner], outcomes[runner_up]))
    gained = paired.count((True, False))
    lost = paired.count((False, True))
    pair_count = len(BRANCHES) * (len(BRANCHES) - 1) // 2
    p_value = paired_p_value(gained, lost)
    return {
        "case": case.title, "contact_rate": arena.contact_probability, "prior": prior,
        "seed": first_seed, "rounds": rounds,
        "wins": dict(wins), "plants": dict(plants), "timeouts": dict(timeouts),
        "leader": winner, "runner_up": runner_up, "gained": gained, "lost": lost,
        "paired_p": p_value,
        "clears_pair_screen": p_value < 0.05 / pair_count,
    }


def audit_full_rounds(rounds: int, seed: int, rules: str = "v1") -> dict:
    counts = Counter()
    arena = arena_for(rules)
    for setup, strategy, run_seed in product(SETUPS, ("A", "B", "reactive"), range(seed, seed + rounds)):
        caller = scripted_caller(strategy)
        frames = play(run_seed, setup, caller, arena)
        verify_replay(frames)
        if run_seed == seed:
            require(frames == play(run_seed, setup, caller, arena), "full-round replay changed")
        counts[frames[-1].reason] += 1
    return dict(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", type=int, default=200, help="seeds per scenario, prior, rate and batch")
    parser.add_argument("--full-rounds", type=int, default=200, help="seeds per setup and caller")
    parser.add_argument("--seed", type=int, default=101_000_000)
    parser.add_argument("--rules", choices=tuple(RULES), default="v1")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    if min(args.rounds, args.full_rounds) < 1:
        parser.error("round counts must be positive")
    full = audit_full_rounds(args.full_rounds, args.seed, args.rules)
    blocks = []
    for case, rate, prior, batch in product(practice_cases(), (0.10, 0.25, 0.40), PRIORS, (0, 1)):
        first_seed = args.seed + 10_000 + batch * args.rounds
        entry = audit_block(case, arena_for(args.rules, contact_probability=rate), prior, first_seed, args.rounds)
        blocks.append(entry)
        if not args.json:
            print(f"{case.title} | {rate:.2f} | {prior:<9} | batch {batch + 1} | "
                  f"{entry['leader']} {entry['wins'][entry['leader']]}/{args.rounds} | "
                  f"paired {entry['gained']}/{entry['lost']} | clears screen {entry['clears_pair_screen']}", flush=True)
    if args.json:
        print(json.dumps({"full_round_endings": full, "blocks": blocks}, indent=2))
    else:
        print(f"Verified {sum(full.values())} full rounds and "
              f"{len(blocks) * args.rounds * len(BRANCHES)} practice branches.")


if __name__ == "__main__":
    main()
