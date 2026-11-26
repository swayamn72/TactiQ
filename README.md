# TactiQ simulator

TactiQ runs a local scripted 5v5 round for a VALORANT coaching project.
It uses an original two-site zone graph built around Ascent's mid-control and
rotation decisions. All rounds are generated locally from a seed.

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
