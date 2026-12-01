# TactiQ simulator

TactiQ is a local VALORANT decision-coaching prototype. It simulates
seeded 5v5 rounds on an original two-site map inspired by Ascent's Mid
control and rotations. The review tool compares calls from synthetic
starting states.

## 3D sightline prototype

```powershell
py graybox.py
py graybox.py --view
```

The original test section has a plaza, a raised walkway and a separate
platform visible across the lane. The headless run compares clear, wall,
and smoke cases using the same scripted route. The optional Tk window
lets you step through each case with the arrow keys and switch cases
without changing ticks.

### Run and review an original 3D 5v5 round

```powershell
py tactiq.py --arena geometry --setup a-heavy --seed 7
py tactiq.py --window --setup balanced --seed 7 --view attackers
py round_review.py --interactive --rounds 200
py round_review.py --practice --rounds 100
py round_review.py --scenario-file examples/mid_round.json --interactive
```

The geometry arena interpolates movement along the original zone graph
and uses finite rays between tokens. Walls and smoke block the ray.
Visible contacts can end with both tokens surviving. The optional local
viewer shows physical positions and can hide defenders the attackers
haven't seen. The default `tactiq.py` command still selects the zone
simulator for historical benchmark comparisons.

The round-review demo compares five synthetic branches against the selected
call. It uses matched hidden-state seeds and shows paired gains and losses.
The scenario file describes a pre-plant state with public information. Omit
eliminated attackers from `attackers`. Each sighting uses a defender ID,
zone and age in ticks. A zero-age site report fixes the recorded occupants
there for the toy snapshot. Use `checked_sites` to record a currently
checked site with zero contacts. The optional `recorded_call` sets the default comparison.
`recorded_outcome` and `source_note` add review context without changing
the simulated state. Simulation results depend on those layout assumptions.
The `examples/` folder includes Mid, B Entry, and late-round scenarios.
Practice mode opens those three exercises with only the attacking team's
starting information. After you pick a call, it shows a replay, what
changed before commitment or planting, and results under three assumptions
about unseen defenders.

See the [simulation completion report](SIMULATION_REPORT.md) for the
acceptance checks, sensitivity sweep, and remaining model limits.

## Reinforcement learning roadmap

The [RL plan](RL_PLAN.md) holds the roadmap, every pre-registration and
every results log; [HANDOFF.md](HANDOFF.md) has the current status. In
short: a headroom probe showed the original rules gave decisions little
value; the `approach-range` rule set fixed that; the layout-versus-call
game is solved exactly; a belief filter over hidden defender layouts lets
PPO beat the scripted follow-up by about 4 points; and a common-random-numbers
advantage gave no gain at equal cost on that one-step decision.

```powershell
py -B value_of_information.py --split train --rounds 8000 --rules approach-range --attackers 5 --fakes
py -B simulation_audit.py --rules approach-range --rounds 50 --full-rounds 50
py -B matrix_game.py --rules approach-range --rounds 300
py -B followup_headroom.py --rounds 2000 --belief
py -B followup_learning.py --train-rounds 3000 --eval-rounds 3000 --train-seed 130000000 --eval-seed 131000000 --cache tmp-cache
py -B crn_learning.py --train-rounds 3000 --eval-rounds 3000 --train-seed 130000000 --eval-seed 131000000 --cache tmp-cache
```

- `rules.py`: named rule sets. `v1` is the default and reproduces every
  earlier result; `approach-range` (defenders rotate on attackers seen near
  a site, 10-unit sight range) is used for new RL work, with five attackers.
- `value_of_information.py`: blind, observation and layout-oracle first-call
  callers fit on calibration seeds and scored on separate seeds.
- `matrix_game.py`: layout-versus-call zero-sum game solved by RM+,
  fictitious play, double oracle and (with scipy) LP, with exploitability.
- `followup_headroom.py` and `belief.py`: the follow-up decision after
  holding or scouting, and a posterior over hidden layouts with a QMDP caller.
- `followup_learning.py`: bandit PPO for the follow-up with plain or belief
  features. `crn_learning.py`: the same with a common-random-numbers advantage.
- `--cache` directories hold large decision files; keep them out of git.

### Run a local playtest

```powershell
py round_review.py --playtest --rounds 100
py playtest_summary.py --demo
py playtest_summary.py path-to-first-export.json path-to-second-export.json
```

Start a new window for each participant. Ask them to complete the three
situations and export their responses at the end. The window collects an
initial call and reason before revealing the replay, then a final call,
reason, and optional note about what felt unclear or unrealistic. It uses
a random session ID and exports JSON locally on request.
The walkthrough shows which words a person supplies and which outcomes
the simulator computes, using example answers written for the demo.
The summary command groups real exports by session and puts the two
explanations side by side for manual review.

Review each before-and-after pair for a specific decision factor such as
the clock, a fresh sighting, or route risk. Record whether that factor was
already present, appeared after the review, or stayed unclear. Group repeated
confusion separately from changed calls. A player who keeps the same call
can still gain a clearer explanation.

```powershell
py round_review.py --scenario-file examples/mid_round.json --sensitivity --rounds 500
py round_review.py --case mid --rounds 1000 --reference commit-b --json
py round_review.py --scenario-file examples/mid_round.json --replay scout-a --json
py round_review.py --case mid --rounds 500 --contact-rate 0.15 --holding-bonus 0.10
py train_local.py --geometry-curriculum --steps 35000 --seed 7 --entropy-bonus 0.03 --eval-seed 91000000 --eval-rounds 900 --output tactiq-geometry-ppo.json
py probe_costs.py --geometry --no-removals-control --origin Mid --clock 22
py first_call_fit.py --ppo-checkpoint tactiq-geometry-ppo.json
```

The removal control is an offline counterfactual. It matches each probe's
stopping tick, suppresses removals before commitment, and resets the random
stream for the final call in each comparison arm.

## Run a round

Python 3.10 or later is sufficient. There are no third-party dependencies.

```powershell
python tactiq.py --seed 7 --setup a-heavy --call reactive --view attackers
python tactiq.py --seed 7 --setup a-heavy --call reactive --view spectator
python tactiq.py --seed 7 --setup a-heavy --call A --view spectator
python tactiq.py --benchmark 1000 --seed 0
python -m unittest -v
```

The attacker replay includes the team's positions, last-known sightings with
ticks, the Spike state, and utility left. The spectator replay includes both
teams and the underlying events. Try the fixed `A` call against the same setup to
compare the decisions.

The benchmark runs each caller and defender setup over the same sequence of
seeds. It prints attacker wins, rounds with a plant, and average round length.
Supply `--setup` to limit the comparison to one defender setup.

## Compare mid-round calls

```powershell
python scenarios.py --rounds 1000 --seed 0
python scenarios.py --scenario late-stack --replay rotate --seed 7
python scenarios.py --scenario stale-sighting --replay clock-aware --seed 7
```

The early and late starts share the same recent sighting and positions.
Only the clock changes. In the stale-sighting start, the hidden setup can
vary by seed and the clock-aware caller holds for one tick to refresh the
team's information. Each caller uses the same sequence of starting seeds.
The clock-aware rule budgets for travel and an uncontested plant, so an
otherwise feasible rotation can still fail if a defender delays it.

## Train one attacking caller

The Gymnasium environment samples synthetic mid-round starts. Waiting advances
one tick. Committing selects a site and lets the existing scripted players finish
the round. The reward is +1 for an attacker win, -1 for a loss, and 0 while waiting.
Evaluation uses different clock, sighting-age, and starting-zone combinations.

```powershell
py training_cases.py --rounds 400
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-rl.txt
.\.venv\Scripts\python.exe train.py --steps 20000 --eval-rounds 400
```

The baseline command only needs Python. The training command checks the
Gymnasium interface, trains on CPU, saves a checkpoint, and prints scores against
the same held-out seeds used by the scripted callers.

### Train without installing packages

`train_local.py` runs clipped PPO with a small linear policy and value function
using only Python. Its inputs include sighting age and how much time remains
after travel and an uncontested plant. It uses the same simulator, action
semantics, and held-out evaluation as the Gymnasium script.

```powershell
py train_local.py --steps 20000 --seed 7
py train_local.py --load tactiq-local-ppo.json --replay late-stack
```

### Test when waiting is useful

```powershell
py wait_cases.py --rounds 400
py train_local.py --wait-curriculum --steps 40000 --seed 7 --eval-seed 40000000 --eval-rounds 800 --output tactiq-wait-ppo.json
py train_local.py --wait-curriculum --load tactiq-wait-ppo.json --eval-seed 40000000 --eval-rounds 800
```

The scouting experiment pairs identical attacker observations with two
different defender setups. Waiting one tick refreshes the sighting. The
benchmark contrasts waiting with time in hand against waiting just before
the plant deadline. Training and evaluation use separate combinations of
clocks and sighting ages, and the report counts first calls by clock.

### Measure the value of a fresh sighting

```powershell
py wait_diagnostic.py --rounds 400
```

The diagnostic compares four hidden defender layouts with identical initial
attacker observations. For each seed it runs both immediate calls and both calls
after a one-tick wait. It selects the best fixed call and a sighting-to-call
rule on calibration seeds, then scores them on a separate set of seeds.
`Instant info` is a counterfactual that gives the caller the refreshed sighting
without spending the tick. Its gain over the fixed call measures the value of
information. Comparing it with actual waiting isolates the cost of that tick.

### Train on the diagnostic layouts

This curriculum starts with fresh sightings so PPO can practice choosing a site
after scouting. It then switches to stale sightings, where the policy has to
choose whether to spend a tick for an update. Observations distinguish a site
in view with no defenders sighted from a site the team hasn't checked.
Rewards still come from round
outcomes. Evaluation includes hidden layouts omitted from the main early-round
training cases and reports which actions the policy chose at each deadline.

```powershell
py train_local.py --diagnostic-curriculum --steps 60000 --seed 7 --eval-seed 60000000 --eval-rounds 1200 --output tactiq-scouting-ppo.json
py train_local.py --diagnostic-curriculum --load tactiq-scouting-ppo.json --eval-seed 60000000 --eval-rounds 1200 --replay-eval-seed 60000000
```

Use the stronger scouting layouts to test the same decision when a fresh
sighting has more impact on the best call. The evaluation adds two defender
layouts absent from training and uses a different set of clocks and sighting
ages. The tight-deadline cases reuse the earlier layouts, where waiting can
turn a plant into a timeout. All layouts start with three active attackers
from the original five.

```powershell
py wait_diagnostic.py --strong-scouting --seed 71000000 --rounds 400
py train_local.py --strong-scouting --steps 60000 --seed 11 --eval-seed 72000000 --eval-rounds 1200 --output tactiq-strong-scouting-ppo.json
py train_local.py --strong-scouting --load tactiq-strong-scouting-ppo.json --eval-seed 72000000 --eval-rounds 1200 --replay-eval-seed 72000000
```

Seed 11 learned to scout when there was time and matched the scripted scout on
this evaluation set. Seed 7 made the same decisions as the clock-only rule.

To measure training-seed sensitivity, run the same seeds with and without an
entropy bonus, which gives the policy an incentive to keep trying alternative
actions. The sweep evaluates every run on the same separate seed batch and
reports first calls and post-scout decisions alongside wins.

```powershell
py scouting_sweep.py
```

With training seeds 7, 11, 23, and 37 and evaluation seeds starting at
73000000, the 0.03 bonus matched the scripted scout on all four runs.
Without a bonus, three runs matched it and seed 7 matched the clock-only rule.

### Evaluate new starting positions

```powershell
py generalization.py
py generalization.py --load tactiq-strong-scouting-ppo.json
```

The first command trains an entropy-bonus policy on the existing curriculum.
Both commands evaluate four new defender layouts at four starting zones and
two clocks. The fixed and one-wait reference callers are selected on separate
calibration seeds. The report also counts waits that open a view of a site and
extra waits after the first tick. See [the handoff](HANDOFF.md) for project
context and how to continue the experiment.

Train with varied starting zones and symmetric A and B inputs, then run the
frozen benchmark and a reserved suite using different layouts and clocks.

```powershell
py train_local.py --map-curriculum --steps 100000 --seed 7 --entropy-bonus 0.03 --eval-seed 76000000 --eval-rounds 600 --output tactiq-map-ppo.json
py generalization.py --load tactiq-map-ppo.json
py generalization.py --reserved --load tactiq-map-ppo.json
```

### Test site selection with broader defender layouts

The shortest-route baseline uses the Spike carrier's location and the
public map. The calibrated reference uses separate calibration seeds to
select a call for each starting zone and clock. The fresh suite uses three
layouts held out from both map curricula.

```powershell
py train_local.py --broad-layouts --steps 100000 --seed 7 --entropy-bonus 0.03 --eval-seed 78000000 --eval-rounds 600 --output tactiq-broad-ppo.json
py generalization.py --fresh --load tactiq-broad-ppo.json
py generalization.py --reserved --load tactiq-broad-ppo.json
py generalization.py --load tactiq-broad-ppo.json
```

### Measure scouting on the move

```powershell
py probe_benchmark.py
py probe_benchmark.py --solo
py probe_benchmark.py --split
```

The scout orders move the team to A Entry or B Entry and return control when
a teammate arrives or the round ends. The benchmark compares an immediate
site call, scouting followed by a fixed call, and scouting followed by a
call based on observed defenders. Both post-scout callers take the same
route, so their difference measures the value of acting on the sighting.
Call selection uses separate calibration and evaluation seeds.

Solo scout orders advance one tick at a time. A non-carrier moves while the
rest of the team holds. Sightings are shared immediately, including any
sighting made on the tick the scout is eliminated. The solo benchmark
hands control back on a contact en route, on arrival, on loss of the
scout, or when the round ends. Its fixed and sighting-based callers stop
scouting at the same point. The report also counts early calls and scout
eliminations.

The split orders send one player to scout while the others move toward the
opposite entry. The fallback-only caller uses contacts and site views
available to the rest of the team. The informed caller also uses the scout's
reports. Both callers take the same route and stop scouting at the same point.

```powershell
py probe_costs.py
py probe_costs.py --site B
```

The cost diagnostic compares a fixed site call made immediately, after a
hold of exactly the probe's duration, and after the actual solo or split
probe. Its clock-only control advances time without resolving contacts,
since even a stationary hold can trigger contests. It reports paired
pre-commit player counts, carrier travel remaining, and plant timeouts.

## Simulation rules

- Everyone starts active. Attackers execute team orders. After a plant,
  defenders regroup at Defend Spawn and retake together.
- Movement takes a fixed number of ticks per edge. Attackers can see defenders
  in the same zone or on a site from its entry. Abstract randomized contests
  only occur when both teams occupy the same zone.
- The attacking team can spend one smoke charge for a temporary contest bonus
  at the selected site. The Spike can be dropped and recovered.
- Planting and defusing require consecutive uncontested ticks on the site.
  The pre-plant clock ends the round unless the Spike is planted by the
  deadline. A planted Spike can still detonate after all attackers are out.

To try a different caller, pass a function to `tactiq.play(seed, setup, caller)`.
It receives only the attacking team's immutable observation and returns a
`Call` for the next tick. This prototype includes scripted policies and
synthetic rounds only.
