# TactiQ project handoff

## Latest: RL direction (2026-11-30)

The user wants TactiQ to become a substantial RL project. The working plan,
ranked ideas, phase acceptance metrics and a status table are in
[RL_PLAN.md](RL_PLAN.md). Read it before starting RL work and update its
status table when a phase changes.

Key finding: `value_of_information.py` fits tabular first-call policies on
calibration seeds and scores them on separate seeds. On the geometry broad
curriculum, perfect knowledge of the hidden layout is worth roughly 2 to
3.5 pp out of sample (an in-sample upper bound of about 9 pp), while
per-seed hindsight wins about 50%. Encounter randomness dominates the first
call, which explains why the geometry PPO and first-call fit tied the
shortest-route script. The earlier strong-scouting result shows sequential
information can matter more in other setups. The proposed next step is
environment v2 (numbers-aware contests and reactive defenders) gated by
that probe, then an exact matrix-game Nash baseline and a belief-state
caller. The user approved the v2 defaults; `rules.py` implements them as
named arena rule sets (`v1` unchanged and pinned by `test_rules.py`). The
first v2 gate run failed: attacker win rates fell to 11 to 16% and layout
value stayed near 1 pp. See the Phase 1 results log in RL_PLAN.md.
A follow-up showed rotations fire in about 95% of rounds regardless of the
call, likely because vision is unlimited, so fakes cannot work; tuning stopped and a
trigger redesign awaits the user. `matrix_game.py` (Phase 2) solves the
v1 layout-versus-call game exactly: value about 44%, but the balanced
"Sites and spawn" layout nearly dominates, so the attacker's equilibrium
mix is unstable across seed batches.

Redesign (approved by the user, 2026-11-30): rotations count only attackers
seen at a site entry or on a site, sightlines have a 10-unit range, and
the probe uses five attackers. The `approach-range` rule set passed the
Phase 1 gate on untouched seeds (observation gain +5.1 pp, layout-only gain
+8.8 pp) and the full simulation audit. Its matrix game makes layouts matter
(cells 31% to 87%) and identifies scout A as the least exploitable call in
both seed batches. Phase 3 (belief-state caller) is next, on
`approach-range` with five attackers. `v1` remains the default everywhere.

Phase 3 (2026-12-01): belief only helps after the first call, so the
headroom was measured at the follow-up decision (`followup_headroom.py`;
gate passed, +2.4 to +4.4 pp for a layout oracle over the scripted
follow-up). `belief.py` tracks a posterior over the 10 layouts with
contact-free shadow rounds; a QMDP follow-up beats the script by 2.6 to
3.5 pp on untouched seeds, matches an observation table fit on 20,000
starts while needing only 300, and loses to the script on unseen layouts.
Belief PPO (`followup_learning.py`) then passed both pre-registered
criteria: +4.2 pp over the scripted follow-up at 30,000 episodes and
+4.6 pp over PPO without belief features at 1,000 episodes. It is the
first learned caller to clearly beat a script. Phase 4 (`crn_learning.py`,
common-random-numbers advantage at equal playouts) gave no advantage on
this one-step decision: the learned critic is already a good baseline and
the second playout costs as much as it saves. A multi-step version is the
open part of Phase 4. Commits no longer carry an AI co-author
trailer, at the user's request.

Environment: `py` (Python 3.14.0) has numpy 2.3.3 but no scipy,
matplotlib, gymnasium or torch. `C:\Users\swaya\anaconda3\python.exe`
(3.14.6) adds scipy 1.18.1 and matplotlib 3.11.2. Keep the simulator and
tests dependency-free, and ask the user before installing packages.
The suite now has 86 tests, all passing under both interpreters.

```powershell
py -B value_of_information.py --split eval --rounds 6000
py -B value_of_information.py --split train --rounds 20000
```

## Current direction

The simulation MVP passed its software acceptance audit. See
[SIMULATION_REPORT.md](SIMULATION_REPORT.md) for the 1,800 full rounds,
54,000 practice branches, and sensitivity results. The next stage is
player and real-match validation.

The user pointed out that agents should be able to see and contest players
across zones, then asked for 3D. They agreed to an original geometry test
section after discussing the exact Ascent level and Riot's asset policy.
`graybox.py` runs a deterministic route with finite 3D eye-to-eye ray
checks against wall boxes and timed smoke volumes. `graybox_view.py` is
the optional local replay. The clear case reports at tick 5, four ticks
before the scout reaches the entry. The wall case never reports and the
smoke case first reports at tick 10, when the smoke expires.

The optional 5v5 geometry arena is now integrated. Run
`py tactiq.py --arena geometry` for text or `py tactiq.py --window` for
the local replay. The 3D arena uses an original map on the existing
weighted graph. Agents interpolate along edges, can hold in transit,
and must backtrack before a redirect if already moving along a different
edge. Finite rays gate observations and potential contests across zones.
Walls and active smoke block sight. Visible pairs may survive a tick.
At most one contested pair is selected per player per tick, with a small
advantage for the stationary token. Viewpoints assume no facing direction.
The encounter odds and route timings are simulator assumptions.

### Round review demo

Run `py round_review.py --interactive` or add
`--scenario-file examples/mid_round.json` to review a hand-authored
pre-plant practice scenario. The interface can play or step the replay,
switch between attacker and spectator perspectives, and compare five
calls in the background. It uses the selected call as the paired reference.
Any recorded outcome in an annotation is displayed separately from model
results. Use `--sensitivity` to compare the uniform, A-leaning and B-leaning
layout assumptions in the terminal. Use `--replay scout-a --json` for an
attacker-filtered timeline.

On 1,000 matched synthetic Mid starts with 22 ticks, the default
geometry review produced 18.2% for immediate A, 22.7% for immediate B,
24.3% for hold and read, 23.0% for scout A and 21.9% for scout B.
These are model outputs for the documented layout distribution.
`py round_review.py --case mid --rounds 1000` reproduces the comparison.

Two 35,000-step geometry PPO runs won 182 of 900 held-out rounds. The
saved `tactiq-geometry-ppo.json` model selected the same initial calls as
the shortest-route script on all 900 starts. A paired-outcome fit in
`first_call_fit.py` saw all five alternatives at each of 3,600 training
starts. It won 220 of 1,200 held-out rounds versus 236 for both PPO and
the shortest-route baseline. Its experimental weights are saved in
`tactiq-first-call.json` and are separate from the review UI.

The pre-commit removal control now runs on the geometry arena. At Mid with
22 ticks, holding for the solo B probe duration won 22.9%. The normal solo
probe won 17.7%, and suppressing only the probe removals raised that to
19.9%. The same controls for the split probe were 22.6%, 19.6%, and 21.0%.
That accounts for part of the gap to holding.

### Practice mode

Run `py round_review.py --practice --rounds 100`. The window uses the three
annotated examples in `examples/`. It shows attacker information before
the decision and reveals the selected replay, recorded call, and paired
synthetic comparisons only after the player submits. Replay notes summarize
the first new contact, the final site and the plant or round end. The
results show whether top calls change under different assumptions about
unseen defenders.

The local playtest flow is ready at `py round_review.py --playtest --rounds 100`.
It captures a call and explanation before the replay, then a revised or
unchanged call, a reason, and optional friction feedback. Participants
export their three responses as JSON under a randomly generated session ID.
All three flows and the export were exercised with synthetic responses.
Run `py playtest_summary.py --demo` for a walkthrough of which words a
person supplies and how they are exported. Pass actual export paths to
`playtest_summary.py` to compare reasons by participant session. The demo
record is excluded from that summary.

The next product check is whether real VALORANT players can explain why
they would keep or change their call after using the practice mode. Player
feedback and hand-annotated VODs remain future milestones. Keep unseen
opponents and eventual outcomes out of the decision input. Use the
scripted synthetic comparison as the reference until a learned policy
beats it on a broader benchmark.

TactiQ is a **VALORANT post-match decision coaching project**. The current
deliverable is a local, headless 5v5 simulator and a trained attacking caller.
The first research question is whether the caller can use the clock and
limited information to decide when to commit, rotate, or scout. The user
wants work carried through implementation and verification with minimal
interruption and plans to cross-check at the end.

## Scope and decisions

- The user wanted all ten players on the map before training. Each round has
  five attackers and five defenders, with some scenario starts representing
  players already eliminated. Scripted players execute team-level calls.
- The user wanted a real VALORANT map as the reference. We agreed to use an
  original two-site zone graph inspired by Ascent's Mid and rotation decisions.
  Travel uses weighted graph edges, and encounters are abstract and seeded.
- One PPO policy plays the attacking IGL. It sees attacker observations only.
  Hold advances one tick; A or B commits the team for the rest of the round.
  Rewards come from the terminal win or loss. Full multi-agent learning and
  self-play are potential extensions.
- All current experiments use synthetic rounds. The later coaching plan is
  to hand-label moments from VODs or streams, keep the actual outcome separate,
  and distinguish what spectators saw from what the team could have known.
  Start with timestamps, clock, active players, Spike state, available utility,
  teammate zones and enemy sightings. Real match ingestion is future work.

## Where to work

| File | Purpose |
|---|---|
| [tactiq.py](tactiq.py) | Seeded round engine, graph, attacker observations and text replay |
| [scenarios.py](scenarios.py) | Synthetic mid-round starts and scripted call comparison |
| [training_cases.py](training_cases.py) | Shared action transitions and evaluation |
| [train_local.py](train_local.py) | Standard-library clipped PPO with a linear actor and critic |
| [train.py](train.py) | Optional Gymnasium and Stable-Baselines3 CPU PPO entry point |
| [wait_diagnostic.py](wait_diagnostic.py) | Paired experiments for information gain and delay cost |
| [diagnostic_curriculum.py](diagnostic_curriculum.py) | Scouting layouts and warm-up with fresh sightings |
| [scouting_sweep.py](scouting_sweep.py) | Matched training-seed comparison for the entropy bonus |
| [generalization.py](generalization.py) | Held-out starting-zone and defender-layout evaluation |
| [test_tactiq.py](test_tactiq.py) | Simulator and local training regression tests |
| [value_of_information.py](value_of_information.py) | Calibrated blind, observation and layout-oracle first-call headroom (RL Phase 0 gate) |
| [RL_PLAN.md](RL_PLAN.md) | RL roadmap, ranked ideas, acceptance metrics and status |
| [rules.py](rules.py) | Named geometry-arena rule sets: `v1` (default, pinned by `test_rules.py`), `crossfire`, `rotations`, `v2`, `approach-rotations`, `approach-range` (recommended for RL), `v3` |
| [followup_headroom.py](followup_headroom.py) | Second-decision headroom and belief QMDP follow-up on matched copies |
| [followup_learning.py](followup_learning.py) | Bandit PPO for the follow-up decision with plain or belief features |
| [crn_learning.py](crn_learning.py) | Phase 4: common-random-numbers advantage vs learned critic at equal playouts |
| [belief.py](belief.py) | Layout posterior from attacker observations via contact-free shadow rounds |
| [matrix_game.py](matrix_game.py) | Layout-versus-call zero-sum game: RM+, fictitious play, double oracle, optional LP, exploitability |

Run commands from the repository root in PowerShell. The dependency-free
path uses the installed Python launcher. The optional library installation
previously failed through the session proxy, so the verified training path
is `train_local.py`.

```powershell
py -B -m unittest -v
py -B tactiq.py --seed 7 --setup a-heavy --call reactive --view attackers
py -B wait_diagnostic.py --strong-scouting --seed 71000000 --rounds 400
py -B scouting_sweep.py
py -B generalization.py
```

## Results leading to the current experiment

1. The initial policy learned to rotate when the clock allowed it, but it
   never waited on 1,400 evaluation rounds. On the larger batch it won
   76.8% compared with 76.9% for the clock-aware script.
2. The first paired scouting scenarios offered little reward for waiting.
   The scripted scout gained six wins in 800 rounds over always committing A.
   A diagnostic then separated the gain from new information and the cost of
   using a tick to get it.
3. Stronger layouts raised the selective-scout benefit. At 17 ticks, the
   best fixed call won 28.2%, and waiting for a sighting won 36.9%.
   At four ticks, the separate tight-deadline cases showed that waiting
   turned 281 immediate plants into timeouts out of 1,600 trials.
4. On the stronger curriculum, seed 11 learned to scout, with 405 wins in
   1,200 held-out rounds, matching the scripted scout. Seed 7 matched the
   clock-only rule with 321 wins. The `tactiq-strong-scouting-ppo.json`
   checkpoint is the seed 11 model without the entropy bonus.
5. The entropy sweep used training seeds 7, 11, 23 and 37 and 900 evaluation
   rounds starting at seed 73000000. With a 0.03 bonus, all four runs
   matched the scripted scout and averaged 32.6% wins. Without the bonus,
   three runs matched it and the mean was 30.7%.

## Generalization benchmark

The suite tests A Entry, West, Courtyard and B Entry with five or 18 ticks
left and four defender layouts held out of training. A fixed-site reference
and an observation-based scout reference are calibrated per zone and clock
on separate seeds. The scout reference gets one chance to wait and branches
on the fresh sightings available to the attacking team. The learned policy
can wait repeatedly as in normal simulation. The table reports extra waits
so repeated waiting cannot be mistaken for gathering more information.

Each model was evaluated on 6,400 rounds starting at evaluation seed
74000200. The fixed reference won 28.8% and the calibrated scout reference
won 29.0%. The entropy-bonus seed 7 model won 19.8%, and the saved seed 11
model won 20.9%. Both matched or slightly exceeded the calibrated scout at
A Entry. With 18 ticks left, both waited on every West and Courtyard
start even though holding there never gave them a view of a site. At B
Entry, the bonus policy won zero rounds at both clocks, compared with
27.1% and 40.1% for the calibrated reference. Its training starts were
all at A Entry, and its features include an A Entry flag and explicit
visibility features for Site A.

The next experiment trained with varied starting zones and represented
visibility, sighting age and nearby entry information symmetrically for A
and B. The curriculum in [map_curriculum.py](map_curriculum.py) includes
zones where holding cannot reveal either site. The saved
`tactiq-map-ppo.json` checkpoint uses the site-symmetric encoder and seed 7
with a 0.03 entropy bonus over 100,000 decisions.

The saved model won 29.0% on the frozen suite, tied with the calibrated
reference to one decimal place. It waited once at A Entry with 18 ticks
left and never waited elsewhere in that suite. On the separate 3,600-round
reserved suite it won 28.5%, up from 23.7% for the older saved model but below
the calibrated reference at 36.2%. The reserved layouts and clocks were
excluded from training. Two of those starting zones also appear in training,
while Attack Spawn is new to this curriculum.

A second training run with seed 11 also scored 29.0% on the frozen suite.
It waited in 1,600 rounds, and every wait gave it a view of a site. Neither
run waited more than once in any frozen case.

## Site selection under hidden layouts

The broad curriculum added six training layouts and Attack Spawn starts.
The training budget, seed, encoder and exploration bonus matched the
previous map run. The saved `tactiq-broad-ppo.json` policy scored 28.8%
on the frozen suite and 28.5% on the reserved suite. On the fresh
7,200-round suite it scored 43.9%, versus 44.2% for the previous map policy,
44.0% for the shortest-route script, and 45.4% for the best fixed calls
selected on separate calibration seeds. The calibrated scouting reference
scored 44.8%. The broader policy never waited in these three benchmarks.

For a controlled comparison, start at Mid with 15 ticks, three attackers,
seven-tick-old sightings and seeds 79000000 through 79000399 per layout.
The attacker observations are identical across the two layout pools.
Immediate A and B win rates were 50.8% and 31.5% on the reserved pool,
and 41.3% and 47.9% on the fresh pool. A caller restricted to that
observation cannot infer which hidden pool applies.

## Scouting on the move

`Call.SCOUT_A` and `Call.SCOUT_B` move the team to a site entry. The shared
transition returns control when a teammate arrives or the round ends.
The current PPO checkpoints still use their original three actions.

`py probe_benchmark.py` compares immediate commitment, a scout route with
a fixed follow-up, and that same route with a follow-up selected from fresh
sightings. It learns the fixed and sighting-based calls on calibration
seeds. The second batch used `--seed 81000000 --rounds 200`.

From Mid with 22 ticks, scouting B and using the sighting won 45.7% versus
42.1% for the same route with a fixed follow-up. That still fell short of
committing immediately at 46.9%. The second batch showed the same ordering
at 43.7%, 41.4% and 45.6%. Scouting A from Mid improved on immediate
commitment in both batches, but its fixed follow-up did better than its
sighting-based follow-up. The benchmark therefore supports a route effect
and a limited information effect. It still lacks a case where using the
sighting reliably beats both alternatives.

The solo scout experiment adds `Call.SOLO_A` and `Call.SOLO_B`. Each
advances one tick. A single non-carrier moves, the rest hold, and all
observed contacts are shared immediately. The caller can change orders
before arrival. Reports survive the scout's elimination in last-seen
memory. The benchmark makes the next decision at arrival, at the first
contact after leaving the origin, on scout loss, or at the end of the
round. Run `py probe_benchmark.py --solo` and repeat with
`--seed 82000000 --rounds 200`.

From Mid with 22 ticks left, sending a solo scout toward A and using the
report won 43.0%, versus 36.3% on the same scouting route with a fixed
follow-up and 46.9% for immediate commitment. The scout reported en
route in 300 of 1,500 rounds and was eliminated during the probe in
364. The second batch showed the same ordering at 41.1%, 36.2% and
46.5%. With eight ticks left, scouting produced many timeouts and nearly
always lost. The report was useful, but its benefit still fell short
of the cost of the probe.

The split probe adds `Call.SPLIT_A` and `Call.SPLIT_B`. One non-carrier
scouts while the Spike carrier and remaining teammates move to the opposite
entry. The benchmark separates a fixed follow-up, a follow-up using only
what the main group sees, and a follow-up that can also use the scout's
report. All three take the same route and stop at the same time.

At Mid with 22 ticks, the stronger split direction was scouting B while
the main group moved toward A. Across 1,500 evaluation rounds, the
informed split won 35.9%, versus 35.3% with main-group information,
36.1% with a fixed follow-up, 43.0% for the earlier solo-A scout with the
team holding, and 46.9% for immediate commitment. On the second seed batch,
the informed split, the solo scout and immediate commitment won 33.5%,
41.1% and 46.5%. Reproduce the split runs with `py probe_benchmark.py --split`
and `py probe_benchmark.py --split --seed 82000000 --rounds 200`.

## What scouting costs

Run `py probe_costs.py` for the matched diagnostic. It holds the seed,
starting state and final site call constant. Each probe is compared with
immediate commitment, a clock-only counterfactual, and a stationary hold
of the same duration. The clock-only control skips contacts. The
scout-versus-hold difference includes changes in position, player losses,
Spike state and subsequent encounters.

On 1,500 Mid starts with 22 ticks and a fixed A follow-up, immediate
commitment and the clock-only control both won 49.4%. A duration-matched
hold won 49.5%, solo scouting B won 33.0%, and split scouting B won
31.8%. The split advanced the surviving carrier by 3.1 travel ticks
relative to hold but averaged 0.59 fewer attackers and left the Spike on
the ground in 116 cases where the hold retained a carrier. At eight ticks,
the clock-only control fell from 45.7% to 0.5%. Split movement recovered
909 plants that timed out in the hold group, reaching a 27.9% win rate.
A separate seed batch confirmed both clock regimes, and the fixed B
follow-up also showed a movement-related drop with 22 ticks left.

Keep the map checkpoint for regression. Before adding these orders to PPO,
inspect which simulated encounters cause the long-clock losses. An
offline counterfactual can keep the same probe stopping tick and suppress
only its token removals. That would distinguish the contribution of
pre-commit losses from the remaining effect of the route and arrival
positions. Keep that control out of normal gameplay.

## Repository and collaboration

The remote is [swayamn72/TactiQ](https://github.com/swayamn72/TactiQ). An
earlier push attempt from the agent was blocked by restrictions on `.git`
writes and the network proxy. The user completed the initial Git setup from
PowerShell. Run `git status --short --branch` before any commit or push to
distinguish the tracked baseline from subsequent local experiments.
`main` tracks `origin/main`. As of 2026-11-30 everything is committed
and pushed: the simulation audit, playtest flow and report, the RL plan,
the value-of-information probe, the rule sets and the matrix game. The
user authorized periodic commits and pushes for the RL work stream.
The suite passed 65 tests at the simulation handoff and has 86 now, with
`py -B -m unittest -q`.
