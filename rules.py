"""Named rule sets for the 3D geometry arena.

`v1` is the accepted simulation MVP and stays the default everywhere so the
historical benchmarks reproduce. `v2` adds two dynamics proposed in
RL_PLAN.md and approved by the user on 2026-11-30:

- crossfire: each extra teammate with a clear line to the same opponent
  shifts the contest odds by 0.10, capped at 0.20 either way;
- reactive defenders: once defenders see at least two attackers, every
  defender except one anchor per site rotates toward the threatened site
  after a two-tick delay. A later sighting of the threshold near the other
  site retargets the rotation.

The v2 gate failed because rotations fired from the starting positions in
about 95% of rounds. The redesign sets, also approved by the user on
2026-11-30, count only attackers seen at a site entry or on a site
(`approach-rotations`), add a 10-unit sight range (`approach-range`), and
combine both with crossfire (`v3`).
"""

from dataclasses import replace

from arena import Arena

RULES = {
    "v1": Arena(),
    "crossfire": Arena(crossfire_bonus=0.10, crossfire_cap=0.20),
    "rotations": Arena(rotate_threshold=2, rotate_delay=2, site_anchors=1),
    "v2": Arena(crossfire_bonus=0.10, crossfire_cap=0.20, rotate_threshold=2, rotate_delay=2, site_anchors=1),
    "approach-rotations": Arena(rotate_threshold=2, rotate_delay=2, site_anchors=1, rotate_trigger="approach"),
    "approach-range": Arena(
        rotate_threshold=2, rotate_delay=2, site_anchors=1, rotate_trigger="approach", sight_range=10.0,
    ),
    "v3": Arena(
        crossfire_bonus=0.10, crossfire_cap=0.20, rotate_threshold=2, rotate_delay=2, site_anchors=1,
        rotate_trigger="approach", sight_range=10.0,
    ),
}


def arena_for(name: str, **overrides: float) -> Arena:
    if name not in RULES:
        raise ValueError(f"unknown rule set {name!r}; choose from {', '.join(RULES)}")
    return replace(RULES[name], **overrides) if overrides else RULES[name]
