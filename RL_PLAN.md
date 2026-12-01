# TactiQ reinforcement learning plan

Written 2026-11-30 at the hand-over from the simulation MVP. This is the
working plan for turning TactiQ into a research-grade RL project. Read
[HANDOFF.md](HANDOFF.md) for the history and [SIMULATION_REPORT.md](SIMULATION_REPORT.md)
for the accepted simulator. Update the status table at the end of this file
whenever a phase starts, finishes, or changes direction.

**Current state (2026-12-02):** phases 0 to 3 are done or nearly done,
phase 4's one-step version is done with a negative result, and phases 5
and 6 have not started. The status table in section 7 has the summary and
completion weights; each phase's pre-registration and results log follows
its plan entry in section 5 (logs were appended in the order runs
happened). Planned items that were not built: the defender action
interface and `env.py` from Phase 1 (deep copies of `Round` serve as the
branching mechanism instead).

## 1. Diagnosis: why PPO keeps tying the scripts

The geometry PPO and first-call fit on the broad curriculum matched, never
beat, the shortest-route script. The value-of-information probe explains
why for that setting: a single first call followed by the scripted review
follow-ups. It plays each start under all five review calls with the same
seed, fits tabular callers on calibration seeds and scores them on separate
evaluation seeds. The in-sample oracle is scored on its own calibration
seeds and is an upper bound inflated by selection.

| Split (calibration + evaluation starts) | Best fixed call | Observation table | Layout only | Observation + layout | In-sample oracle (upper bound) | Per-seed hindsight |
|---|---:|---:|---:|---:|---:|---:|
| `eval` (6,000 + 6,000; 3 layouts) | 18.6% (hold) | 17.3% | 17.8% | 19.0% | 21.1% | 45.8% |
| `train` (20,000 + 20,000; 10 layouts) | 23.1% (hold) | 23.9% | 26.5% | 26.1% | 31.9% | 50.1% |

- Conditioning the first call on everything the attacker can see gains
  +0.8 pp (SE 0.3) on the training distribution and loses 1.3 pp (SE 0.5)
  on the evaluation distribution. Picking a per-cell best call overfits
  when true differences are this small.
- Perfect knowledge of the hidden defender layout is worth roughly
  **2 to 3.5 pp out of sample** on the training distribution (layout-only
  table +3.4 pp over blind; observation + layout +2.3 pp, SE 0.3, over the
  observation table) and at most about 0.4 pp on the evaluation
  distribution. The in-sample bound caps it at about 9 pp and 2.5 pp.
  The observation + layout cells average only 22 calibration starts on
  `train`, so that column is a lower bound.
- Choosing the best call in hindsight for each seed would win roughly half
  of all rounds. Almost all of that gap is encounter randomness that no
  first call can control.

Scope: this is a first-call measurement on the geometry broad curriculum.
Sequential information can matter more elsewhere. On the earlier
strong-scouting curriculum, waiting for a sighting won 36.9% against
28.2% for the best fixed call, and PPO matched that scout (HANDOFF,
"Results leading to the current experiment").

In this setting the environment, not the algorithm, is the bottleneck.
Defenders never move before the plant, contests are independent 25% coin
flips, and the first call explains little of the outcome. A stronger
learner has little to find. Reproduce with:

```powershell
py -B value_of_information.py --split eval --rounds 6000
py -B value_of_information.py --split train --rounds 20000
```

Treat these two numbers as the **Phase 0 gate** for every environment
change: no new dynamics go to PPO until the probe shows decision-relevant
structure (see the acceptance metrics in Phase 1).

## 2. Headline research question

> Can a learned in-game leader beat scripted and equilibrium baselines
> when defenders hide their setup **and adapt to what they see**, and can
> we measure how exploitable each caller is?

This framing produces a defensible result even if PPO only ties: each
phase below compares learning against an exactly computable reference
(a Nash equilibrium, a Bayes posterior, or a seed-matched oracle).

## 3. Ranked ideas

| Rank | Idea | Why it is interesting | Exact reference | Cost |
|---:|---|---|---|---|
| 1 | **Environment v2 with adaptive defenders** | Creates real information value and timing trade-offs. Prerequisite for everything else. | VoI probe | Medium |
| 2 | **Normal-form Nash + PSRO / fictitious play** | Defender picks a layout, attacker picks a call. Payoffs come from the existing matched-branch machinery. Solve exactly, then show learners converge and plot exploitability. | LP equilibrium | Low to medium |
| 3 | **Belief-state caller (POMDP)** | Finite layout pool means the exact Bayes posterior is computable. Compare a memory-based PPO caller, a belief-feature PPO caller, QMDP and POMCP. | Bayes filter, layout oracle | Medium |
| 4 | **Common-random-numbers policy gradient** | The seeded simulator can replay any state under every action. Use `R(seed, a) - mean_b R(seed, b)` as a low-variance advantage. Measure sample efficiency against GAE. Few RL environments allow this. | Same-seed branches | Low |
| 5 | **Two-sided extensive-form self-play** | Learn defender rotations and attacker calls together, with a league or PSRO over policies. Report exploitability via trained best responses. | Phase 2 matrix as a sanity check | High |
| 6 | **Adversarial environment design (PAIRED / ACCEL)** | A layout generator proposes defender setups that maximize the attacker's regret. Directly hardens the caller against the "unseen layout" failures seen at B Entry. | Fixed held-out suites | Medium |
| 7 | **Per-player MAPPO with a centralized critic** | Who peeks, who trades, when to drop the Spike. Most "game-like" but needs v2 micro rules. | Team-level caller | High |
| 8 | **Coaching integration** | "How exploitable was your call?" Explanations from equilibrium and belief, not raw win rates. Offline RL from annotated VODs later. | Practice mode | Medium |

Recommended portfolio core: **1 → 2 → 3 → 4**, then 5 or 6 depending on
results. Ideas 7 and 8 are stretch goals.

## 4. Tooling facts

- `py` is Python 3.14.0 with **numpy 2.3.3** and no scipy, matplotlib,
  gymnasium or torch. Earlier notes said numpy was unavailable; that is
  no longer true.
- `C:\Users\swaya\anaconda3\python.exe` is Python 3.14.6 with numpy 2.5.4,
  **scipy 1.18.1** and **matplotlib 3.11.2**. The full suite passes there too.
  Torch is not installed in either interpreter.
- Plan numpy-first. Keep the simulator and its tests dependency-free so
  `py -B -m unittest -q` keeps working. Put numpy-only learners in new
  modules and skip their tests when numpy is missing. Use scipy only for
  the LP in Phase 2, with a pure-numpy fallback (fictitious play or regret
  matching converges to the same value for small matrices).
- Ask the user before installing anything. `pip` previously failed through
  a proxy.
- Simulation is cheap: all five review branches of one geometry start take
  about 3 ms, so 20,000 paired starts run in about a minute.

## 5. Implementation plan

Each phase lists new files, acceptance metrics and a reproduction command.
Keep v1 dynamics as the default and gate every change behind a flag or a
`Rules` dataclass so existing benchmarks remain reproducible.

### Phase 0: value-of-information gate (done)

- `value_of_information.py`, `test_value_of_information.py`.
- Output: blind, observation-table and layout-oracle win rates fit on
  calibration seeds and scored on evaluation seeds, with paired standard
  errors.

### Phase 1: environment v2 with decision-relevant structure

Goal: make the first call and mid-round reads matter, without making the
game trivial.

These are simulation design decisions, which the user drives. The user
approved items 2 and 3 and, after v2 failed, the `approach-range` redesign
(both 2026-11-30). Items 4 and 5 were not built.

1. **`rules.py`** — a frozen `Rules` dataclass carried by `Round`
   (`Rules.v1()` reproduces today's numbers exactly; add a regression test
   comparing seeded outcomes of v1 against the current code).
2. **Numbers-aware contests.** Replace the independent per-pair coin with
   odds that depend on how many teammates have a clear sightline to the
   same opponent (crossfire and trades). Expose `contact_probability`,
   `crossfire_bonus`, `holding_advantage`. Lower per-contact variance is a
   knob, not a goal: aim for hindsight minus best-fixed-call below 20 pp.
3. **Reactive defenders.** A scripted defender controller with parameters
   `rotate_delay`, `rotate_threshold` and `anchor` per site. When a defender
   or teammate sights at least `rotate_threshold` attackers, off-site
   defenders rotate after `rotate_delay` ticks. Rotation creates the core
   trade-off: showing presence at one site pulls defenders off the other
   (fakes and lurks become meaningful).
4. **Defender action interface.** `Round.step(call, defender_call=None)`
   so a policy can later replace the script. Defender observations mirror
   attacker observations (own team, last-seen attackers, Spike sound when
   planted).
5. **`env.py`** — a small Gym-style wrapper without the gymnasium
   dependency: `reset(seed) -> obs`, `step(action) -> obs, reward, done, info`,
   `legal_actions()`, `observation_vector()`, and `branch(action)` that
   copies the round for same-seed counterfactuals. Both sides use it.

Acceptance:
- Every v1 benchmark command in HANDOFF reproduces its numbers with
  `Rules.v1()`.
- With v2 on the training distribution, the VoI probe shows observation
  gain over blind of at least 3 pp and the **layout-only** table beating
  blind by at least 5 pp out of sample, each with SE at most 0.7 pp. Use
  the layout-only column because it has thousands of starts per cell; the
  observation + layout column is too sparse to gate on unless every cell
  has at least 200 calibration starts. If v2 fails, tune or redesign before
  any training.
- The 1,800-round audit in `simulation_audit.py` passes under v2.

`value_of_information.py --rules` exists. `simulation_audit.py --rules` is
still planned, so the "audit passes under v2" item has not been run.

```powershell
py -B value_of_information.py --rules v2 --split train --rounds 20000
py -B simulation_audit.py --rules v2 --rounds 200 --full-rounds 200   # planned
```

### Phase 1 results log

**2026-11-30, first gate run (failed).** The user approved the defaults
(crossfire +0.10 per extra teammate with a clear line, capped at 0.20;
rotation after two attackers are seen, two-tick delay, one anchor per
site). `rules.py` implements them as named sets on the geometry arena.
`v1` stays the default and `test_rules.py` pins its outcomes to commit
72e0681. Probe: `py -B value_of_information.py --rules <set> --split train --rounds 20000`
(calibration seeds from 96,000,000, evaluation from 97,000,000).

| Rule set | Best fixed | Observation table | Layout only | Obs + layout | In-sample bound | Hindsight | Obs gain (SE) | Layout gain over obs (SE) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 | 23.1% | 23.9% | 26.5% | 26.1% | 31.9% | 50.1% | +0.8 (0.3) | +2.3 (0.3) |
| crossfire | 15.8% | 16.2% | 17.1% | 16.9% | 22.2% | 38.0% | +0.4 (0.2) | +0.7 (0.2) |
| rotations | 14.6% | 17.1% | 17.3% | 18.1% | 23.2% | 37.5% | +2.5 (0.3) | +1.0 (0.2) |
| v2 | 11.4% | 12.0% | 12.0% | 13.0% | 17.6% | 28.6% | +0.6 (0.2) | +1.0 (0.2) |

Reading: both mechanics mainly made the game harder for attackers. The
broad curriculum starts three attackers against five defenders, and
crossfire rewards the larger group. With the base rate this low the
absolute-pp gate is not comparable across sets. Rotations did triple the
observation gain, the first sign that attacker observations matter.
The probe's branches also cannot express a fake (show at one site, then
hit the other), which is what rotations are meant to reward.

Next (one round, then stop tuning): add fake-then-hit branches, log when
rotations fire, and calibrate each set to a matched blind win rate with
new named sets, leaving `v2` as approved. Tune on fresh seed ranges and
confirm once on an untouched range. Any restated gate is recorded here as
a revision made after this failure.

**2026-11-30, diagnostic round (stopping rule reached).** The probe gained
`--fakes` (walk toward one entry for 4 ticks, then commit to the other site),
`--attackers` (survivors at the start; the curriculum uses 3) and a log of
when rotations fire. Tuning seeds: calibration 98,000,000 and evaluation
99,000,000, 8,000 + 8,000 training-distribution starts each.

| Rule set, attackers | Blind | Obs table | Layout only | In-sample bound | Hindsight | Obs gain (SE) | Fakes (A-then-B / B-then-A) | Rotation fired |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1, 3 | 22.7% | 23.7% | 25.9% | 35.5% | 52.8% | +1.1 (0.5) | 8.1% / 8.8% | n/a |
| v1, 5 | 40.9% | 42.9% | 45.6% | 55.4% | 72.4% | +2.1 (0.5) | 19.2% / 20.4% | n/a |
| crossfire, 3 | 16.0% | 15.2% | 17.2% | 26.0% | 40.4% | -0.8 (0.4) | 6.6% / 6.1% | n/a |
| crossfire, 5 | 45.7% | 46.4% | 46.8% | 58.6% | 75.3% | +0.6 (0.5) | 24.5% / 25.4% | n/a |
| rotations, 3 | 14.9% | 17.3% | 17.3% | 27.1% | 41.0% | +2.4 (0.4) | 8.6% / 7.1% | 90-97% |
| rotations, 5 | 29.0% | 32.8% | 33.2% | 44.4% | 62.5% | +3.8 (0.5) | 18.3% / 16.8% | 90-98% |
| v2, 3 | 11.4% | 12.0% | 12.2% | 21.2% | 32.9% | +0.6 (0.4) | 7.3% / 5.4% | 88-96% |
| v2, 5 | 37.7% | 39.1% | 39.1% | 51.5% | 69.4% | +1.4 (0.5) | 27.0% / 23.5% | 89-98% |

Findings:
- Rotations fire in about 95% of rounds under every call, including hold,
  about 3.5 ticks after the start (5 to 7.5 for fakes). Defenders see two attackers almost immediately and
  rotate toward the site nearest the attackers' start (likely because vision has
  no range or facing limit; not isolated experimentally). The attacker's call
  does not cause the rotation, so a fake has nothing to exploit. This is
  why rotations raise the observation gain (where you stand decides where
  defenders go) but not the layout value.
- Fakes lose to every direct call: the walk costs too much clock.
- Five attackers restore base rates without changing the conclusion. No
  set reaches +5 pp layout-only over blind. The closest is v1 with five
  attackers at +4.7 pp.
- Crossfire with three attackers lowers the observation gain below zero.

Decision: stop parameter tuning per the stopping rule. The defaults approved
for v2 do not create fake or timing leverage. A redesign is a simulation
design choice for the user. Candidates, in recommended order:
1. Trigger rotations only on attackers seen **at a site entry or on a site**
   (not anywhere on the map), so the attackers' route causes the rotation.
2. Give sightlines a range limit (for example 10 units) so presence has to be
   shown deliberately.
3. Make the default curriculum start with five attackers.
Phase 2 can proceed on v1 meanwhile; it does not depend on v2.

**2026-11-30, redesign (gate passed).** The user approved the redesign:
rotations count only attackers seen at a site entry or on a site
(`rotate_trigger="approach"`), sightlines have a 10-unit range
(`sight_range=10.0`; Mid to either site is 11.4 units), and the probe uses
five attackers. New named sets: `approach-rotations` (trigger only),
`approach-range` (trigger and range) and `v3` (both plus crossfire). `v1`
is unchanged and its fingerprint test still passes. Before the
confirmation run, `approach-range` was named the primary candidate because
it is simpler and led on the tuning seeds.

Tuning seeds (calibration 105,000,000, evaluation 106,000,000, 8,000 + 8,000,
five attackers, fakes on):

| Rule set | Blind | Obs table | Layout only | In-sample bound | Hindsight | Obs gain (SE) |
|---|---:|---:|---:|---:|---:|---:|
| v1 | 41.7% | 43.0% | 46.4% | 56.0% | 72.2% | +1.3 (0.5) |
| rotations | 29.8% | 32.4% | 33.0% | 44.1% | 63.2% | +2.6 (0.5) |
| approach-rotations | 31.6% | 33.7% | 34.6% | 46.3% | 64.7% | +2.1 (0.5) |
| approach-range | 36.3% | 40.3% | 44.1% | 53.4% | 67.3% | +4.0 (0.5) |
| v3 | 47.1% | 50.7% | 53.9% | 63.2% | 74.6% | +3.6 (0.5) |

Confirmation on untouched seeds, run once (calibration 107,000,000,
evaluation 108,000,000, 20,000 + 20,000, five attackers, fakes on):

| Rule set | Blind | Obs table | Layout only | Obs + layout | Hindsight | Obs gain (SE) | Layout-only gain over blind (SE) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| v1 | 41.5% | 43.2% | 45.9% | 45.1% | 71.9% | +1.6 (0.3) | +4.3 (0.3) | fail |
| **approach-range** | 36.1% | 41.2% | 44.9% | 46.9% | 67.7% | **+5.1 (0.3)** | **+8.8 (0.4)** | **pass** |
| v3 | 46.7% | 50.9% | 54.5% | 56.3% | 74.6% | +4.3 (0.3) | +7.8 (0.3) | pass |

```powershell
py -B value_of_information.py --split train --rounds 20000 --calibration-seed 107000000 --seed 108000000 --rules approach-range --attackers 5 --fakes
py -B simulation_audit.py --rules approach-range --rounds 200 --full-rounds 200
```

- Both gate metrics clear their bars (3 pp and 5 pp) by more than ten SEs.
  The first-call decision now depends on what the attackers see and on the
  hidden layout, which v1 lacked.
- The full simulation audit (1,800 full rounds, 54,000 practice branches)
  passes under `approach-range` and `v3`. Phase 1 acceptance is met for
  `approach-range`.
- Still missing: fakes lose under every set (19 to 29%), and rotations
  still fire in 75 to 91% of rounds, now because the committed attack
  reaches a site entry. Fake leverage would need a cheaper fake (for
  example one player showing at an entry) and is left for later.
- `v1` stays the default everywhere. Promoting `approach-range` with five
  attackers to the default for new RL work is recommended; historical
  benchmarks keep `v1`.

### Phase 2: normal-form game, exact Nash and exploitability

Goal: a clean game-theory result on top of the matched-branch machinery.

1. **`matrix_game.py`** — build `M[i, j]` = attacker win rate when the
   defender plays layout `i` (from a pool of 10 to 30 layouts, including a
   v2 rotation parameter) and the attacker plays strategy `j` (the five
   review calls, optionally small scripts such as "solo scout A then commit
   to the empty site"). Use common seeds across all cells; store the matrix
   with seeds and standard errors as JSON.
2. **Exact solution.** Solve the zero-sum game by LP (scipy `linprog`) with
   a numpy fallback (regret matching to a small duality gap). Report game
   value, both mixed strategies and the support.
3. **Learning dynamics.** Fictitious play, regret matching and PSRO with an
   exact best-response oracle. Plot exploitability versus iterations
   (matplotlib in the Anaconda interpreter, or JSON plus a later chart).
4. **Coaching hook.** For each practice scenario, report the minimax call
   and how much a defender could exploit the player's chosen call.

Acceptance: LP and iterative solvers agree to within 0.5 pp on game value;
exploitability curves reach below 1 pp; equilibrium strategies are stable
across two disjoint seed batches (check with the same sign-test style used
in SIMULATION_REPORT).

Implemented; see the Phase 2 results log for findings.

```powershell
py -B matrix_game.py --rules v2 --rounds 2000 --json matrix-game-v2.json
& C:\Users\swaya\anaconda3\python.exe -B matrix_game.py --rounds 2000 --replicate-seed 103000000 --plot matrix-game.png
```

### Phase 2 results log

**2026-11-30, v1 layout-versus-call game.** `matrix_game.py` builds the
10 broad layouts x 5 review calls matrix from a fixed public start (five
attackers at Mid, 22 ticks, sightings six ticks old) with common seeds in
every cell. A test checks that the attacker observation is identical across
all ten layouts, so the game is a genuine simultaneous-move zero-sum game.
It solves the game with RM+, fictitious play and a double-oracle (PSRO with
exact best responses) loop in pure Python, plus scipy's LP when available.
Each cell has 2,000 seeds (SE about 1.1 pp).

```powershell
& C:\Users\swaya\anaconda3\python.exe -B matrix_game.py --rounds 2000 --seed 102000000 --replicate-seed 103000000 --json matrix-game-v1.json --plot matrix-game-v1.png
py -B matrix_game.py --rounds 300   # quick pure-Python run, no LP or chart
```

| Seed batch | Game value | LP value | Attacker equilibrium | Defender equilibrium |
|---|---:|---:|---|---|
| 102,000,000 | 43.3% | 43.35% | scout A 100% | Sites and spawn 100% |
| 103,000,000 | 44.2% | 44.16% | hold 61%, commit B 24%, commit A 16% | Sites and spawn 50%, A and East 31%, B and courtyard 19% |

- Solvers: RM+, fictitious play, double oracle and LP agree on the value to
  within 0.1 pp. RM+ reaches exploitability below 0.01% within 400
  iterations; fictitious play needs about 20,000 for 0.03%. Double oracle
  terminates after adding 3 to 6 layouts and 3 to 4 calls. Acceptance met.
- Stability: **not met for strategies.** The value replicates (43.3% vs
  44.2%), but the attacker's equilibrium mix changes completely between
  batches. The batch-1 mix guarantees 42.5% on batch 2, 1.7 pp below
  batch 2's value.
- Why: the balanced "Sites and spawn" layout is the defender's best or
  near-best row against every call, and against it all five calls fall
  within about 3 pp. The game is nearly degenerate, the matrix version of
  the Phase 0 finding. The pure-call exploitability column is the useful
  coaching number: committing A or B blindly gives up 5 to 9 pp to a
  best-responding defender; hold and scouts give up 0 to 4 pp.
- `matrix-game-v1.json` holds both matrices, standard errors, curves and the
  double-oracle history; `matrix-game-v1.png` plots the exploitability curves.

Next for Phase 2: rerun once Phase 1 has a rule set where layouts matter,
and expand attacker strategies to small policies (scout then read) so the
equilibrium is less flat. The machinery is ready.

**2026-11-30, `approach-range` game.** Same start and seeds as the v1 run.

```powershell
& C:\Users\swaya\anaconda3\python.exe -B matrix_game.py --rules approach-range --rounds 2000 --seed 102000000 --replicate-seed 103000000 --json matrix-game-approach-range.json --plot matrix-game-approach-range.png
```

| Seed batch | Game value | LP value | Attacker equilibrium | Defender equilibrium |
|---|---:|---:|---|---|
| 102,000,000 | 41.6% | 41.60% | scout A 100% | Sites and spawn 100% |
| 103,000,000 | 42.5% | 42.53% | commit A 57%, commit B 43% | Sites and spawn 94%, B and spawn 6% |

- Layouts now matter: cells range from 31% to 87% (v1: 34% to 66%).
  Committing into a stacked site loses about 33%; hitting the empty site
  wins about 80%.
- "Sites and spawn" is still the defender's equilibrium, and against it
  the calls are within about 6 pp, so the attacker mix still flips between
  batches (batch-1 mix guarantees 40.7% on batch 2, 1.8 pp below its value).
- Stable across both batches: the pure-call exploitability. Scout A gives up
  0.0 and 1.9 pp to a best-responding defender; every other call gives up
  8 to 11 pp. In v1 the spread was 0 to 9 pp with no consistent winner.
  This is the first robust coaching recommendation from the game.
- Next: add small scout-then-read policies and fakes as attacker
  strategies, and more balanced defender layouts, so the equilibrium is
  less dominated by one layout.

### Phase 3: belief-state caller

Goal: show the value of reasoning about hidden defenders.

1. **`belief.py`** — exact posterior over the finite layout pool given the
   attacker's observation history. With static defenders the likelihood is
   0 or 1 (consistency of sightings and checked sites, as in
   `review_scenario.AnnotatedCase.hypotheses`). With v2 rotations, use a
   particle filter that simulates defender scripts forward.
2. **Callers to compare** on the same seeds:
   - PPO with current features;
   - PPO with belief features appended (posterior mass per site, expected
     defenders per site);
   - PPO with memory (stack the last k observations; numpy MLP);
   - QMDP: `argmax_a sum_layout b(layout) Q_oracle(layout, a)` using the
     Phase 0 oracle table;
   - POMCP / determinized MCTS that samples layouts from the belief and
     rolls out with the simulator.
3. **Metric:** fraction of the gap between observation table and layout
   oracle that each caller closes, with paired SEs.

Acceptance: at least one learned caller beats the best scripted caller by
a margin larger than twice its paired SE on a held-out layout suite.

### Phase 3 pre-registration (2026-12-01, written before any Phase 3 run)

Correction: the ~6 pp gap between the observation table and the layout
oracle on `approach-range` was measured at the first call, where the
attacker observation is identical across layouts (verified by
`test_matrix_game.py`). A belief at that moment equals the prior, so that
gap is not headroom for a belief caller. Belief can only help at a later
decision, after holding or scouting has produced sightings.

Step 1, headroom at the second decision (`followup_headroom.py`):
- Rules `approach-range`, five attackers, training distribution.
- Openers and decision points exactly as in `review()`: hold for one tick;
  solo scout A or B until arrival, first report or scout loss.
- At the decision point the round is deep-copied (including its random
  state) and both commits are played, so the follow-ups share random numbers.
- Callers: scripted `choose_from_sightings`, best fixed site per opener,
  observation table at the decision point, and layout oracles (initial
  layout, and observation plus layout). Calibration and evaluation seeds
  are disjoint; final numbers come from one run on untouched seeds.
- **Gate:** continue to the belief filter only if, for at least one opener,
  the layout-only oracle beats the scripted follow-up by at least 2 pp with
  the paired difference above 2 SE. Otherwise record that the scripted
  heuristic already captures the available information.

Step 2 (only if step 1 passes): exact consistency belief over the 10
layouts from the observation history alone, using zone multisets (defender
names leak layout order and must be ignored), plus a QMDP follow-up.
Main result in-distribution on fresh seeds; held-out layouts reported
separately as a misspecification test, since the belief cannot contain
an unseen layout.

### Phase 3 results log (2026-12-01)

All runs: `approach-range`, five attackers, training distribution unless
stated. Follow-up callers choose commit A or B at the opener's decision point;
both commits are played from deep copies of the round, so they share random
numbers. A test checks the copied scripted follow-up reproduces `review()`
exactly (0 mismatches in 900 checks).

**Step 1 gate (passed).** Calibration 112,000,000, evaluation 113,000,000,
20,000 + 20,000 starts (`followup-headroom-approach-range.json`).

| Opener | Script | Fixed site | Observation table | Layout oracle | Obs + layout | Layout vs script (SE) |
|---|---:|---:|---:|---:|---:|---:|
| hold | 34.1% | 30.4% | 36.2% | 38.5% | 39.9% | +4.4 (0.3) |
| scout A | 37.0% | 31.4% | 40.0% | 39.4% | 40.3% | +2.4 (0.2) |
| scout B | 35.6% | 31.0% | 39.6% | 38.8% | 40.5% | +3.2 (0.3) |

**Step 2: belief filter and QMDP follow-up.** `belief.py` keeps one
contact-free shadow round per candidate layout, built from the public start
with every hidden field replaced, steps it with the attackers' calls and
copies attacker eliminations from the observation. Likelihood per tick uses
zone multisets only: 0.01 per observed defender zone the shadow does not
predict, 0.1 per predicted visible defender not observed. A test checks that
renaming defenders does not change the posterior. The QMDP follow-up picks
the site maximizing the posterior-weighted calibration win rate per opener
and layout.

Belief quality on 600 fresh starts (seeds 114,000,000+): mean posterior on
the true layout 0.75 after hold, 0.93 after scout A, 0.94 after scout B
(prior 0.10); top-1 accuracy 77 to 96%; the true layout was never ruled out.

Main result, untouched seeds (calibration 116,000,000, evaluation
117,000,000, 20,000 + 20,000; `followup-belief-approach-range.json`):

| Opener | Script | Observation table | Layout oracle | Belief QMDP | Belief vs script (SE) | Belief vs table (SE) | Gap closed |
|---|---:|---:|---:|---:|---:|---:|---:|
| hold | 34.6% | 36.8% | 39.5% | 37.3% | +2.6 (0.3) | +0.5 (0.2) | 54% |
| scout A | 36.1% | 39.4% | 39.1% | 39.3% | +3.2 (0.3) | -0.1 (0.2) | 106% |
| scout B | 35.2% | 39.5% | 39.2% | 38.7% | +3.5 (0.3) | -0.8 (0.2) | 88% |

Data efficiency (calibration 120,000,000 with 300, 1,000 or 3,000 starts;
evaluation 121,000,000, 20,000 starts):

| Calibration starts | Belief vs table, per opener (SE 0.2 to 0.3) | Belief vs script |
|---:|---|---|
| 300 | +4.9 / +4.1 / +4.1 | +2.3 / +1.7 / +2.6 |
| 1,000 | +3.2 / +3.5 / +2.7 | +2.8 / +2.4 / +3.5 |
| 3,000 | +1.6 / +1.3 / +1.1 | +2.4 / +2.5 / +3.6 |
| 20,000 | +0.5 / -0.1 / -0.8 | +2.6 / +3.2 / +3.5 |

Held-out layouts (misspecification test, recorded as planned; tables, Q
values and the belief use the 10 training layouts, evaluation uses the 3
fresh layouts; calibration 118,000,000, evaluation 119,000,000, 6,000 + 6,000;
`followup-belief-heldout.json`): every calibrated caller loses to the
hand-written script (belief -2.9 / -1.9 / -1.2 pp, SE 0.4 to 0.5), but the
belief beats the observation table by +0.9 / +1.7 / +2.8 pp (SE 0.3 to 0.5).

Reading:
- Reasoning about hidden defenders beats the scripted follow-up by 2.6 to
  3.5 pp and closes 54 to 106% of the script-to-oracle gap in distribution.
- The belief's advantage over a plain lookup table is data efficiency: it
  reaches its full strength with 300 calibration starts, while the table
  needs about 20,000 to match it. With unlimited data the table catches up.
- With an unseen layout the belief is misspecified and the script is more
  robust; the belief still degrades less than the table.

```powershell
py -B followup_headroom.py --rounds 20000 --calibration-seed 112000000 --seed 113000000
py -B followup_headroom.py --rounds 20000 --calibration-seed 116000000 --seed 117000000 --belief
py -B followup_headroom.py --rounds 20000 --calibration-rounds 300 --calibration-seed 120000000 --seed 121000000 --belief
py -B followup_headroom.py --rounds 6000 --calibration-seed 118000000 --seed 119000000 --belief --split eval --calibration-split train
```

Next for Phase 3: PPO for the follow-up with and without belief features,
compared on sample efficiency against the table and QMDP; then a belief
over richer layout families (or an "other" component) to handle unseen
layouts.

### Phase 3 PPO pre-registration (2026-12-01, before any PPO run)

Task: the follow-up decision (commit A or B) after each review opener, on
`approach-range` with five attackers. `followup_learning.py` trains a
linear-logit PPO policy with a linear critic from bandit feedback: it sees
only the outcome of the site it chose. Two feature sets:
- plain: opener one-hot plus the existing `site_features` observation encoding;
- belief: plain plus the posterior expected number of defenders in each zone
  from `belief.py`.

Training decisions come from seeds 122,000,000 (20,000 starts), evaluation
from untouched seeds 123,000,000 (20,000 starts), greedy actions at
evaluation. Budgets 300, 1,000, 3,000, 10,000 and 30,000 training episodes;
five training seeds per budget and feature set. References at the same
budget: the scripted follow-up, the observation table and QMDP (both fit
with full information, i.e. both outcomes per sampled decision, so they are
upper references, not equal-feedback baselines).

Success criteria, fixed now:
1. Belief PPO beats the scripted follow-up by more than 2 paired SEs at
   30,000 episodes (mean over training seeds).
2. Belief PPO beats plain PPO at 3,000 episodes or fewer by more than
   2 SEs of the across-seed mean difference.
Either result is reported, including failure.

### Phase 3 PPO results (2026-12-02, both criteria passed)

Learning rate 0.2 was chosen on the tuning seeds (124,000,000 and
125,000,000, 3,000 starts each) before the definitive run; 0.05 learned the
same plateau more slowly. Definitive run: training decisions from seeds
122,000,000 (20,000 starts), evaluation on 59,308 decisions from untouched
seeds 123,000,000; five training seeds per cell (`followup-ppo-approach-range.json`).

| Episodes | Plain PPO | Belief PPO | Belief - plain (SE) | Belief vs script | Table* | QMDP* |
|---:|---:|---:|---:|---:|---:|---:|
| 300 | 32.4% | 33.4% | +1.0 (0.3) | -2.3 | 30.9% | 36.8% |
| 1,000 | 34.8% | 39.4% | +4.6 (0.5) | +3.8 | 33.8% | 38.0% |
| 3,000 | 34.8% | 39.2% | +4.5 (0.8) | +3.6 | 35.7% | 38.7% |
| 10,000 | 36.4% | 39.6% | +3.2 (0.3) | +3.9 | 37.0% | 38.3% |
| 30,000 | 38.1% | 39.9% | +1.8 (0.1) | +4.2 | 38.0% | 38.3% |

Scripted follow-up: 35.7%. * Full-information references (both outcomes of
every sampled decision).

- Criterion 1 passed: belief PPO beats the scripted follow-up by 4.2 pp at
  30,000 episodes (paired SE about 0.1 to 0.2 pp).
- Criterion 2 passed: belief PPO beats plain PPO by 4.6 pp (SE 0.5) at
  1,000 episodes and 4.5 pp (SE 0.8) at 3,000.
- Belief PPO plateaus by 1,000 episodes; plain PPO is still 1.8 pp behind
  at 30,000. From 1,000 episodes on, belief PPO also beats the QMDP rule and
  the observation table even though they were fit with full information,
  because its linear policy combines the belief with the clock and position
  features.
- First learned caller in the project to beat a scripted baseline by a
  clear margin.

```powershell
py -B followup_learning.py --cache <dir> --json followup-ppo-approach-range.json
```

### Phase 4: common-random-numbers policy gradient

Goal: a self-contained algorithmic contribution that uses the simulator's
seeding.

1. **`numpy_ppo.py`** — numpy MLP actor-critic (two hidden layers, Adam),
   replacing the linear policy in `train_local.py`. Keep the linear version
   for regression.
2. **CRN advantage.** At sampled decision points, branch the round for every
   legal action with the same seed and use the action's return minus the
   mean branch return as the advantage (no critic needed at those points).
   Mix with GAE elsewhere.
3. **Experiment:** win rate versus environment steps (counting branch steps)
   for GAE PPO, CRN PG and both, five training seeds each.

Acceptance: CRN reaches the GAE plateau with at most half the counted
environment steps, or the write-up explains why not.

### Phase 4 pre-registration (2026-12-01, before the definitive run)

`crn_learning.py` compares two versions of the Phase 3 bandit PPO
(`followup_learning.train`, belief features, learning rate 0.2) on the
follow-up decision:
- critic: one playout per episode, linear critic as the baseline;
- CRN: each episode also plays the other site from the same seed, advantage
  R(chosen) - mean(R(A), R(B)), no critic. Two playouts per episode.
- CRN with equal episodes (twice the playouts), reported only to separate
  variance reduction from its cost.

Budgets 300, 1,000, 3,000, 10,000 and 30,000 simulated playouts; five
training seeds; training decisions from seeds 126,000,000 (20,000 starts),
evaluation on untouched seeds 127,000,000 (20,000 starts). Smoke runs used
seeds 124,000,000 and 125,000,000 with 3,000 starts each.

Success criterion, fixed now: at equal playouts, CRN beats the critic by
more than 2 SEs (across training seeds) at some budget of 3,000 or fewer,
or reaches the critic's 30,000-playout win rate (within 0.5 pp) with at
most half the playouts. Otherwise the write-up explains why not. The smoke
runs leaned towards no advantage for this one-step decision.

### Phase 4 results (2026-12-02, no advantage at equal cost)

Definitive run as pre-registered: training decisions from seeds
126,000,000, evaluation on untouched seeds 127,000,000 (about 59,000
decisions), belief features, five training seeds (`crn-ppo-approach-range.json`).
Scripted follow-up: 35.3%.

| Playouts | Critic PPO | CRN PPO (equal playouts) | CRN - critic (SE) | CRN, equal episodes (2x playouts) |
|---:|---:|---:|---:|---:|
| 300 | 34.4% | 31.7% | -2.7 (1.0) | 35.2% |
| 1,000 | 35.1% | 36.7% | +1.6 (1.4) | 37.3% |
| 3,000 | 39.3% | 38.2% | -1.1 (0.8) | 39.5% |
| 10,000 | 39.5% | 39.2% | -0.3 (0.2) | 39.6% |
| 30,000 | 39.6% | 39.7% | +0.0 (0.1) | 39.7% |

- First clause failed: CRN never beats the critic by more than 2 SEs at
  3,000 playouts or fewer; at 300 it is worse.
- Second clause technically met (CRN reaches 39.2% at 10,000 playouts,
  within 0.5 pp of the critic's 39.6% plateau) but uninformative, because
  the critic itself reaches 39.5% at 10,000. Recorded as no advantage.
- Per episode, CRN helps a little (the equal-episodes arm is at or above the
  critic at every budget), but the second playout costs as much as it saves.
- Why: this is a one-step decision with a binary outcome. A linear critic
  learns a good baseline within a few hundred episodes, and when both sites
  give the same result (most decisions) the CRN advantage is zero, so those
  episodes carry no signal. CRN should matter more in multi-step control,
  where luck accumulates over many ticks and a critic is harder to learn;
  that version (branching mid-round in the full sequential caller) is the
  open part of Phase 4.

```powershell
py -B crn_learning.py --cache <dir> --json crn-ppo-approach-range.json
```

### Phase 5: two-sided self-play (choose 5 or 6 after Phase 3)

- **5. Extensive-form self-play.** Train a defender policy (initial layout
  plus rotation calls) against the attacker with PSRO: keep populations of
  both sides, solve the meta-game with the Phase 2 solver, train best
  responses with numpy PPO. Report exploitability of each population's
  meta-strategy using freshly trained best responses.
- **6. Adversarial environment design.** A layout generator proposes
  layouts and v2 parameters to maximize regret (antagonist minus protagonist
  win rate). Evaluate on the frozen and reserved suites already in
  `generalization.py`, especially the B Entry failures.

### Phase 6 and later (stretch)

- Per-player MAPPO with a centralized critic once v2 has individual peeks,
  trades and Spike drops.
- Practice mode shows equilibrium and belief explanations instead of raw
  win rates.
- Offline RL or behaviour cloning from hand-annotated VOD moments, keeping
  recorded outcomes out of the decision input (see HANDOFF).

## 6. Brainstorm and risks

- **Variance is the enemy.** Report paired differences on common seeds and
  their SEs everywhere. Use the existing sign-test style for claims.
- **Do not overfit the abstraction.** Win rates describe the simulated
  rules, not VALORANT. Keep this caveat in every write-up.
- **Equilibria can be degenerate.** If the matrix game has a pure-strategy
  saddle point, add layouts or v2 rotation parameters until the equilibrium
  is genuinely mixed. That is a check on whether v2 is interesting.
- **Belief features can leak.** Build posteriors only from attacker
  observations. Add a test that two hidden layouts with the same public
  history yield the same belief, as the audit already does for briefings.
- **Compute.** All phases are CPU-sized. Branch sampling in Phase 4
  multiplies steps by the number of actions; count them honestly.
- **Nice demos:** an exploitability curve, a belief heat map on the 3D
  replay, and a practice-mode panel saying "your call is X pp exploitable;
  the equilibrium mixes A 40% / scout B 60%".

## 7. Status

Completion weights used for the overall percentage: phases 0 to 6 count
5, 15, 10, 20, 15, 25 and 10. At 2026-12-02 the roadmap is about 53%
complete (0: 100%, 1: 85%, 2: 80%, 3: 85%, 4: 70%, 5: 0%, 6: 0%) and the
core scope (phases 0 to 4) about 82%.

| Phase | Status | Notes |
|---|---|---|
| 0 VoI gate | Done 2026-11-30 | v1 first-call layout value about 2 to 3.5 pp out of sample; see section 1 |
| 1 Environment v2 | Done (approach-range) | v2 failed; redesign `approach-range` with five attackers passed on untouched seeds (+5.1 / +8.8 pp) and the audit |
| 2 Matrix game | Done on v1 and approach-range | Solvers agree with LP; mix unstable (one layout dominates) but scout A is consistently least exploitable |
| 3 Belief caller | Mostly done | QMDP +2.6 to +3.5 pp; belief PPO +4.2 pp over script and +4.6 pp over plain PPO at 1,000 episodes; open: POMCP, unseen layouts |
| 4 CRN policy gradient | One-step version done (negative) | No advantage at equal playouts on the follow-up decision; multi-step version open |
| 5 Self-play / design | Not started | |
| 6 Coaching integration | Not started; proposed next | Exploitability, belief panel and learned call in practice mode; see HANDOFF |
