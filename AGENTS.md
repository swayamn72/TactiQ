# Working conventions for agents

Start with the "Start here" section of [HANDOFF.md](HANDOFF.md), then the
status table and results logs in [RL_PLAN.md](RL_PLAN.md).

## Decisions and git

- The user owns simulation and product design: rules, parameters, defaults,
  what practice mode shows. Propose with a recommended default and wait.
- Commit and push to `origin/main` as work lands (authorized). Run
  `git status --short --branch` first.
- Never add `Co-Authored-By` or any AI attribution to commits or PRs.
- Do not commit `INTERVIEW_BRIEF.md` (local only) or large `--cache` data.

## Experiments

- Pre-register success criteria in `RL_PLAN.md` and commit before the
  definitive run. Tune on tuning seeds; run the definitive evaluation once
  on untouched seeds. Report paired differences with standard errors.
- Record results, including failures, in the RL_PLAN results logs with the
  exact command and seeds; update the RL_PLAN status table, the HANDOFF
  status table, and README commands.
- `v1` rules remain the default; `test_rules.py` pins v1 outcomes, so any
  engine change must keep that test passing. New RL work uses
  `approach-range` with five attackers.
- At the first call the attacker observation is identical across layouts
  (`test_matrix_game.py` checks this); belief only helps at later decisions.

## Seed ledger (do not reuse for definitive runs)

| Range start | Used for |
|---|---|
| up to 101,010,399 | Pre-RL experiments, simulation audit (see HANDOFF history) |
| 95,000,000 | First informal headroom probe |
| 96,000,000 / 97,000,000 | VoI v1 and first v2 gate (calibration / evaluation) |
| 98,000,000 / 99,000,000 | v2 diagnostic tuning sweep |
| 102,000,000 / 103,000,000 | Matrix game batches 1 and 2 |
| 104,000,000 | `test_matrix_game.py` |
| 105,000,000 / 106,000,000 | Redesign tuning sweep |
| 107,000,000 / 108,000,000 | Redesign confirmation (untouched run) |
| 110,000,000 / 111,000,000 | `followup_headroom.py` defaults, quick runs |
| 112,000,000 / 113,000,000 | Phase 3 headroom gate |
| 114,000,000 | Belief calibration check |
| 115,000,000 / 115,500,000 | Belief tuning and smoke runs |
| 116,000,000 / 117,000,000 | Belief QMDP definitive run |
| 118,000,000 / 119,000,000 | Held-out layout test |
| 120,000,000 / 121,000,000 | Data-efficiency runs |
| 122,000,000 / 123,000,000 | Belief PPO definitive run |
| 124,000,000 / 125,000,000 | PPO and CRN tuning |
| 126,000,000 / 127,000,000 | CRN definitive run |
| 130,000,000 / 131,000,000 | Example and smoke commands in README and HANDOFF (fine for smoke runs, never definitive) |
| **140,000,000 and up** | **Free for new definitive runs** |

## Environment (Windows)

- `py` = Python 3.14.0 with numpy only; Anaconda Python adds scipy and
  matplotlib. No torch. Ask before installing packages.
- Tests: `py -B -m unittest -q`.
- Simulation is CPU-bound and single-threaded: about 3 ms per start for
  five review branches; a 20,000-start run with the belief takes about
  10 minutes. Long runs go in the background; the user allows two cores.
- Bash heredocs containing backslashes or nested quotes have broken here;
  write helper scripts to files instead.
