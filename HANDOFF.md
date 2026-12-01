# TactiQ project handoff

Last updated 2026-12-02 (commit after 523e501). Read this section first; the
sections after "History" are the earlier record, kept for context.

## Start here

### What TactiQ is

TactiQ is a VALORANT post-match decision-coaching project that has grown
into a reinforcement-learning and game-theory testbed. A seeded 5v5
simulator on an original Ascent-inspired map lets every round be replayed
under alternative calls with identical luck (common random numbers). On top
of it sit a coaching tool (round review, blind practice mode, playtest
recording) and a sequence of RL experiments for the attacking in-game
leader's calls under hidden information.

The user started the project and drives product and simulation decisions.
AI assistants (Codex, then Claude) are coding collaborators.

### Rules for any agent working here

- **Read [AGENTS.md](AGENTS.md)** for working conventions (it is short).
- The user decides simulation and product design (rules, parameters,
  defaults). Propose with a recommended default, then wait for approval.
- Commits and pushes to `origin/main` are authorized for the RL work
  stream. **Never add a `Co-Authored-By` or other AI attribution line** to
  commits or PRs (user request, 2026-12-01). Older commits up to 4d5ec64
  carry one; leave history alone unless the user asks.
- Pre-register every experiment's success criteria in `RL_PLAN.md` and
  commit that before the definitive run. Tune only on tuning seeds; run the
  definitive evaluation once on untouched seeds (see the seed ledger in
  AGENTS.md). Record failures as carefully as successes.
- Keep the simulator, tests and learners dependency-free (standard
  library; numpy optional). Ask before installing anything.
- `v1` rules stay the default everywhere so historical numbers reproduce;
  `test_rules.py` pins its outcomes. New RL work uses `approach-range`
  with five attackers.
- `INTERVIEW_BRIEF.md` may exist locally; the user keeps it out of git.
  Update it when results change, but do not commit it.

### Status at a glance (weights from RL_PLAN.md section 7)

About **53% of the RL roadmap** is complete, and about **82% of the core
scope** (phases 0 to 4).

| Phase | Status | Headline result | Main files |
|---|---|---|---|
| Simulator + coaching MVP | Done (before RL work) | 1,800-round audit passes; practice and playtest flows work | `tactiq.py`, `arena.py`, `round_review.py`, `simulation_audit.py` |
| 0 Headroom probe | Done | On v1, knowing the hidden layout is worth only 2 to 3.5 pp; per-seed hindsight about 50%; the environment was the bottleneck | `value_of_information.py` |
| 1 Better simulator | Done (85%) | v2 failed; `approach-range` (rotate only on attackers seen at an entry or site, 10-unit sight range, 5 attackers) passed on untouched seeds: +5.1 pp observation gain, +8.8 pp layout-only gain. Fakes still lose | `rules.py` |
| 2 Exact game theory | Done (80%) | Layout-vs-call zero-sum game; RM+, fictitious play, double oracle and LP agree to 0.1 pp. Mix unstable across seed batches, but scout A is consistently least exploitable (0 to 2 pp vs 8 to 11) | `matrix_game.py` |
| 3 Hidden-defender reasoning | Done (85%) | Belief filter puts 75% (hold) to 94% (scout) on the true layout; QMDP +2.6 to +3.5 pp over the scripted follow-up; belief PPO 39.9% vs script 35.7% (+4.2) and +4.6 pp over plain PPO at 1,000 episodes. Loses to script on unseen layouts | `belief.py`, `followup_headroom.py`, `followup_learning.py` |
| 4 Same-seed (CRN) training signal | One-step version done (70%), negative | No advantage over a learned critic at equal playouts; the second playout costs as much as it saves. Multi-step version open | `crn_learning.py` |
| 5 Two-sided learning | Not started | | |
| 6 Coaching integration | Not started, **proposed next** | | |

Full tables, commands and seed ranges for every number are in the
results logs in [RL_PLAN.md](RL_PLAN.md).

### Recommended next task: Phase 6, coaching integration (proposed, confirm with the user)

Show the research inside practice mode (`practice_view.py`,
`round_review.py`, `review_scenario.py`). After the player commits a call:
1. **Exploitability of the call.** For the scenario's public start, build
   the layout-vs-call matrix (`matrix_game.payoff_matrix`/`solve`, small
   `--rounds` for speed or cached) and show how far a best-responding
   defender pushes the chosen call below the game value, with the most
   robust call.
2. **Belief panel.** Run `belief.LayoutBelief` along the replay and show
   the top layouts with probabilities, updating as sightings arrive.
   Practice scenarios use the `review_scenario` layout pools, not
   `BROAD_LAYOUTS`; either build the belief over the scenario's
   `hypotheses()` or document the mismatch.
3. **Learned call.** Show the belief-PPO follow-up choice (train once with
   `followup_learning.train` on cached decisions and save weights to JSON)
   beside the player's choice and the script.
Keep hidden information out of anything shown before the player commits,
and extend `test_practice.py` to check that. Practice mode currently uses
the default `v1` arena; switching it to `approach-range` is a design
decision for the user.

Other open items, in suggested order: cheaper fakes (one player showing at
an entry); richer attacker strategies and balanced layouts in the matrix
game; POMCP with the simulator as a model; a belief with an "unknown
layout" component for unseen layouts; multi-step CRN in a sequential
caller; Phase 5 two-sided learning (PSRO or PAIRED-style layout generator).

### Repository map

| Area | Files |
|---|---|
| Simulator core | `tactiq.py` (round engine, calls, observations), `arena.py` (3D positions, contests, sight range), `graybox.py` (ray and smoke geometry), `rules.py` (named rule sets), `scenarios.py`, `map_curriculum.py` (layout pools, episode builders, `site_features`) |
| Coaching product | `round_review.py` (review, practice, playtest CLI), `review_scenario.py` (JSON scenarios, layout priors), `practice_view.py`, `review_view.py`, `arena_view.py`, `graybox_view.py` (Tk viewers), `playtest.py`, `playtest_summary.py`, `examples/*.json` |
| Verification | `simulation_audit.py` (`--rules` supported), `simulation-audit.json`, `SIMULATION_REPORT.md`, `test_*.py` (86 tests) |
| Early RL (pre-2026-11-30) | `train_local.py` (pure-Python PPO), `train.py` (optional SB3), `training_cases.py`, `wait_diagnostic.py`, `wait_cases.py`, `diagnostic_curriculum.py`, `scouting_sweep.py`, `generalization.py`, `probe_benchmark.py`, `probe_costs.py`, `first_call_fit.py`, `tactiq-*-ppo.json` and `tactiq-first-call.json` checkpoints |
| RL roadmap | `value_of_information.py` (phases 0 and 1), `matrix_game.py` (2), `followup_headroom.py`, `belief.py`, `followup_learning.py` (3), `crn_learning.py` (4) |
| Result files | `matrix-game-v1.{json,png}`, `matrix-game-approach-range.{json,png}`, `followup-headroom-approach-range.json`, `followup-belief-approach-range.json`, `followup-belief-heldout.json`, `followup-ppo-approach-range.json`, `crn-ppo-approach-range.json` |
| Docs | `HANDOFF.md` (this), `RL_PLAN.md` (plan, pre-registrations, results logs), `README.md` (commands), `SIMULATION_REPORT.md` (MVP acceptance, point in time), `AGENTS.md` / `CLAUDE.md` (agent conventions) |

### How to run

```powershell
py -B -m unittest -q                      # 86 tests, about 3 s
py -B value_of_information.py --split train --rounds 8000 --rules approach-range --attackers 5
py -B matrix_game.py --rules approach-range --rounds 300
py -B followup_headroom.py --rounds 2000 --belief
py -B followup_learning.py --train-rounds 3000 --eval-rounds 3000 --train-seed 130000000 --eval-seed 131000000 --cache tmp-cache
py -B crn_learning.py --train-rounds 3000 --eval-rounds 3000 --train-seed 130000000 --eval-seed 131000000 --cache tmp-cache
py round_review.py --practice --rounds 100   # Tk window
```

`py` is Python 3.14.0 with numpy only. `C:\Users\swaya\anaconda3\python.exe`
adds scipy (LP check in `matrix_game.py`) and matplotlib (`--plot`). The
cached decision files written by `--cache` are large; keep them out of git.

## History: simulation MVP and early RL (before 2026-11-30)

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
`main` tracks `origin/main`. As of 2026-12-02 everything except the local
`INTERVIEW_BRIEF.md` is committed and pushed. The user authorized periodic
commits and pushes for the RL work stream, without AI co-author lines.
The suite passed 65 tests at the simulation handoff and has 86 now, with
`py -B -m unittest -q`.
