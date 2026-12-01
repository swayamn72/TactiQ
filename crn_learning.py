"""Phase 4: common-random-numbers advantage versus a learned critic, at equal simulation cost.

Both learners are the bandit PPO from `followup_learning.py` on the
follow-up decision. The standard learner sees one playout per episode and
uses a linear critic as its baseline. The CRN learner also plays the other
site from the same seed and uses R(chosen) - mean(R(A), R(B)) as its
advantage, which removes the round's shared luck from the signal. Budgets
are counted in simulated playouts, so the CRN learner gets half as many
episodes for the same budget. A third arm gives CRN the same number of episodes
(twice the playouts) to separate variance reduction from its cost.
"""

import argparse
import json
from math import sqrt
from pathlib import Path

from followup_learning import features, load, paired, train
from value_of_information import Options


def run(args: argparse.Namespace) -> dict:
    options = Options(args.rules, args.attackers)
    train_pool = load(args.cache / "followup-train.json", args.train_seed, args.train_rounds, options)
    test = load(args.cache / "followup-eval.json", args.eval_seed, args.eval_rounds, options)
    script = [d.wins[d.script] for d in test]
    belief = args.features == "belief"
    pool = [(features(d, belief), d.wins) for d in train_pool]
    test_x = [features(d, belief) for d in test]
    result = {"features": args.features, "script": sum(script) / len(test), "budgets": {}}
    for budget in args.budgets:
        row = {}
        arms = (("critic", False, budget), ("crn", True, budget // 2), ("crn_same_episodes", True, budget))
        for name, crn, episodes in arms:
            rates, vs = [], []
            for seed in range(args.seeds):
                model = train(pool, episodes, 7000 * budget + seed, lr=args.lr, crn=crn)
                picks = [d.wins[model.act(x)] for d, x in zip(test, test_x)]
                rates.append(sum(picks) / len(test))
                vs.append(paired(picks, script)[0])
            mean = sum(rates) / len(rates)
            se = sqrt(sum((r - mean) ** 2 for r in rates) / max(1, len(rates) - 1) / len(rates))
            row[name] = {"rates": rates, "mean": mean, "seed_se": se, "vs_script": sum(vs) / len(vs)}
        diffs = [c - s for c, s in zip(row["crn"]["rates"], row["critic"]["rates"])]
        dmean = sum(diffs) / len(diffs)
        dse = sqrt(sum((d - dmean) ** 2 for d in diffs) / max(1, len(diffs) - 1) / len(diffs))
        row["crn_minus_critic"] = {"mean": dmean, "se": dse}
        result["budgets"][budget] = row
        print(
            f"{budget:>6} playouts | critic PPO {row['critic']['mean']:.1%} (SE {row['critic']['seed_se']:.1%}) | "
            f"CRN PPO {row['crn']['mean']:.1%} (SE {row['crn']['seed_se']:.1%}) | "
            f"CRN-critic {dmean:+.1%} (SE {dse:.1%}) | CRN with equal episodes {row['crn_same_episodes']['mean']:.1%}", flush=True,
        )
    print(f"Scripted follow-up {result['script']:.1%}; features {args.features}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", default="approach-range")
    parser.add_argument("--attackers", type=int, default=5)
    parser.add_argument("--features", choices=("plain", "belief"), default="belief")
    parser.add_argument("--train-seed", type=int, default=126_000_000)
    parser.add_argument("--train-rounds", type=int, default=20000)
    parser.add_argument("--eval-seed", type=int, default=127_000_000)
    parser.add_argument("--eval-rounds", type=int, default=20000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[300, 1000, 3000, 10000, 30000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.2)
    parser.add_argument("--cache", type=Path, default=Path("."))
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    if abs(args.eval_seed - args.train_seed) < max(args.train_rounds, args.eval_rounds):
        parser.error("training and evaluation seed ranges must not overlap")
    args.cache.mkdir(parents=True, exist_ok=True)
    result = run(args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
