# TactiQ simulation MVP completion report

## Scope and status

The simulation MVP supports a complete local 5v5 round, deterministic
replay, and a practice workflow for comparing attacking calls on an
original two-site 3D arena inspired by Ascent. It runs with standard
Python. The optional local viewer uses Tk. All scenarios, defender
hypotheses, and training rounds in this report are synthetic.

The simulator is ready for a controlled playtest of the review workflow.
Real-match calibration and player validation remain separate milestones.
The estimated win rates in the practice tool describe the simulated
layout distribution, clock, movement rules, and encounter model.

## What was built

| Component | Behavior |
|---|---|
| Round engine | Five attackers and five defenders, objective clock, Spike pickup and drop, plant, defuse, detonation, scripted retakes, and timed smoke |
| Movement | Weighted map edges and interpolated 3D positions. A token can hold in transit or backtrack before redirecting. Pre-plant approaches use the same route constraints for movement and travel estimates. |
| Sight and encounters | Finite eye-to-eye segments can connect separate zones. Wall boxes and timed smoke occlude the segments. Each token can be matched to at most one opposing token per tick, and a visible pair may both survive. |
| Attacker information | Teammate positions, Spike and smoke state, current sightlines, and timestamped observations. The attacker replay filters unseen opponent positions. |
| Calls | Direct A or B, hold and read, or solo scout toward either entry. The simulator also supports scripted team and split scout experiments. |
| Review | Matched simulation of alternatives using the same starting state and seed within each assumption. An attacker or spectator replay and a JSON export allow inspection. |
| Practice | Three exercises from the `examples` directory. The player makes a call before the recorded call, replay outcome, or comparison is revealed. The review explains the first new sighting, the commitment, and the plant or round end. |

The geometry model assumes omnidirectional vision and abstract token
encounters. The default elimination probability is 0.25 per matched
visible pair per tick, with a 0.10 odds adjustment for a stationary
token facing a moving one. These are configurable modeling assumptions.
Movement follows authored edges, and the arena geometry and timing
parameters are independent of VALORANT's map and physics.

## Acceptance checks

**Passed.** The final run covered 1,800 full 5v5 rounds, 54,000
practice branches, and 61 automated tests. The full rounds ended with
793 pre-plant attacker eliminations, 742 defender eliminations, 165
defuses, 91 detonations, and nine pre-plant clock expirations. All
five terminal paths were exercised. The audit exited successfully.

| Check | Verification |
|---|---|
| Round ends and clock remains consistent | The headless audit checks each frame for consecutive ticks, a consistent pre-plant clock, exactly one terminal outcome, and a round deadline bound. |
| State and replay agree | Every frame has consistent active-token geometry, smoke charges never increase, eliminated tokens never return, and the Spike carrier is alive. Selected full trajectories are replayed twice from the same seed. |
| Hidden information stays out of the initial decision | The same public briefing is checked across sampled hidden layouts. Each paired branch has the same complete initial state for a given seed. Every frame's attacker-position export is checked against current observations. |
| Current and historical sightings have different effects | Automated tests pin confirmed defender IDs, verify that checked sites cannot acquire unobserved occupants during scenario initialization, and distinguish a currently checked site from a stale sighting. |
| User workflow runs end to end | A local Tk smoke test exercised all three practice scenarios from briefing through submission, replay, and the result table. It checked that recorded metadata and replay controls were withheld before selection. |

Validation found a scenario-import bug. A site could be marked as
currently checked while the sampler still placed additional unseen
defenders there. The sampler now conditions on the checked-site
occupants and can represent an explicitly checked empty site through
`checked_sites`. The input is rejected if the available template pool
cannot satisfy the public snapshot.

## Evaluation design

The three practice situations are Late Round, Mid, and B Entry. Each
was evaluated with three assumptions about hidden defender placement
(uniform, A-leaning, B-leaning), three contact probabilities (0.10,
0.25, 0.40), and two disjoint seed batches of 200 rounds. Each cell
includes all five candidate calls, for 54 cells and 54,000 completed
practice branches. A separate full-round pass uses three defender
setups, three scripted callers, and 200 seeds per combination.

The statistical screen tests the leading call against the runner-up
using only matched seeds where exactly one branch won. It is a
two-sided exact sign test with a per-cell threshold of 0.005, which
accounts for choosing from ten possible pairs of calls. The screen
measures strength of evidence within a simulator configuration. It
cannot establish that the apparent advantage transfers to real play.
The practice app similarly flags clear differences from the player's
call only after accounting for the number of tested alternatives and
defender assumptions. It still shows raw estimates and ties.

## Results

The table pools both seed batches for the default geometry encounter
rate of 0.25 and uniform defender assumptions. Each entry is attacker
wins out of 400 matched rounds.

| Practice scenario | Commit A | Commit B | Hold, then read | Scout A | Scout B |
|---|---:|---:|---:|---:|---:|
| Late Round | 135 | 114 | 151 | 137 | 140 |
| Mid | 131 | 107 | 142 | 133 | 133 |
| B Entry | 77 | 144 | 139 | 125 | 139 |

Hold had the highest pooled rate in the Late Round and Mid examples.
Commit B had the highest pooled rate at B Entry. These are descriptive
sample results. Across all 54 cells, the leading call never cleared
the paired screen against the runner-up. The smallest top-pair
two-sided p-value was 0.135. Treat the top-call change indicator as
a way to explore uncertainty rather than a definitive recommendation.

Across the two independent batches, the set of tied or leading calls
matched exactly in two of nine configurations for Late Round, two of
nine for Mid, and zero of nine for B Entry. At least one leading call
was shared across batches in two, four, and one configurations,
respectively. This is why the app distinguishes a change in the highest
sampled rate from stronger paired evidence against the user's call.

The aggregate outcome counts, top-two paired counts, seeds, and screen decisions are
in [simulation-audit.json](simulation-audit.json).

## Earlier learning results and limits

- Two geometry PPO runs each used 35,000 decisions and won 182 of 900
  held-out rounds, tying the shortest-route baseline. The saved policy
  made the same first call as that baseline on those 900 starts.
- The direct first-call fit trained on all five branches at 3,600
  synthetic starts. It won 220 of 1,200 comparison rounds, versus
  236 for both PPO and shortest route.
- The review uses matched simulator branches with scripted follow-ups.
  The estimated outcomes depend on those follow-ups, the hidden layout
  pool, and the encounter and timing parameters.
- The validation covers software and synthetic decision behavior.
  A controlled playtest and a small separately annotated VOD set are
  the next checks for coaching impact and agreement with real games.

## Reproduce the checks

Run from the repository root in PowerShell.

```powershell
py -B -m unittest -q
py -B simulation_audit.py --rounds 200 --full-rounds 200
py -B simulation_audit.py --rounds 200 --full-rounds 200 --json
py -B tactiq.py --arena geometry --setup a-heavy --seed 7 --view attackers
py -B round_review.py --practice --rounds 100
```

The report's benchmark uses base seed 101000000 for full rounds.
The practice rounds use 101010000 through 101010199 in batch 1 and
101010200 through 101010399 in batch 2. Reusing the seed ranges across
configurations supports sensitivity comparisons. Treat the two batches
as a replication check and the other cells as different model settings.

The latest implementation and commands are also in [HANDOFF.md](HANDOFF.md)
and [README.md](README.md).

Note added 2026-11-30: this report is a point-in-time record. The suite
had 65 tests at handoff and 69 after the RL Phase 0 probe was added. The
RL follow-up is in [RL_PLAN.md](RL_PLAN.md).
