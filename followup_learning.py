"""PPO for the follow-up commit decision, with and without belief features.

After each review opener (hold, solo scout A, solo scout B) the attacker
chooses commit A or commit B. Decisions are pre-simulated with
`followup_headroom.collect`, which plays both commits from deep copies, so
training can reveal only the outcome of the chosen site (bandit feedback)
while evaluation scores the greedy choice on separate seeds.

The policy is a two-action softmax with linear logits; the critic is linear.
Updates use the clipped PPO objective over batches of episodes. Feature sets:

- plain: opener one-hot + `site_features` (the earlier PPO encoding)
- belief: plain + posterior expected defenders per zone from `belief.py`

References at the same budget (both fit with both outcomes per sampled
decision, i.e. full information): the observation table and QMDP.
"""

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from math import exp, sqrt
from pathlib import Path
from random import Random

from followup_headroom import OPENERS, Decision, collect, fit, qmdp, site_rates
from value_of_information import Options

ZONES = ("A Site", "B Site", "A Entry", "B Entry", "Mid", "Courtyard", "West", "East", "Defend Spawn")


def load(path: Path, first_seed: int, rounds: int, options: Options) -> list[Decision]:
    """Collect decisions with posteriors once and cache them as JSON."""
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        return [
            Decision(r["opener"], tuple(r["observed"]), tuple(r["layout"]), r["script"], tuple(r["wins"]),
                     tuple((tuple(k), p) for k, p in r["posterior"]))
            for r in raw
        ]
    decisions = collect(first_seed, rounds, "train", options, with_belief=True)
    path.write_text(json.dumps([asdict(d) for d in decisions]), encoding="utf-8")
    return decisions


def features(d: Decision, belief: bool) -> list[float]:
    x = [1.0 if d.opener == name else 0.0 for name in OPENERS] + list(d.observed)
    if belief:
        expected = defaultdict(float)
        for layout, p in d.posterior:
            for zone in layout:
                expected[zone] += p
        x += [expected[zone] / 5 for zone in ZONES]
        x += [(expected["A Site"] - expected["B Site"]) / 5]
    return x


def sigmoid(v: float) -> float:
    v = max(-30.0, min(30.0, v))
    return 1 / (1 + exp(-v))


def dot(w: list[float], x: list[float]) -> float:
    return sum(a * b for a, b in zip(w, x))


@dataclass
class Linear:
    actor: list[float]
    critic: list[float]

    def p_b(self, x: list[float]) -> float:
        return sigmoid(dot(self.actor, x))

    def act(self, x: list[float]) -> int:
        return int(dot(self.actor, x) > 0)


def train(
    pool: list[tuple[list[float], tuple[bool, bool]]], episodes: int, seed: int,
    batch: int = 100, epochs: int = 4, lr: float = 0.05, clip: float = 0.2, entropy: float = 0.01,
    crn: bool = False,
) -> Linear:
    """Bandit PPO. With `crn`, each episode also plays the other site from the same seed and the
    advantage is R(chosen) - mean(R(A), R(B)) (common random numbers), costing two playouts."""
    rng = Random(seed)
    size = len(pool[0][0])
    model = Linear([0.0] * size, [0.0] * size)
    used = 0
    while used < episodes:
        n = min(batch, episodes - used)
        used += n
        rollout = []
        same_seed = []
        for _ in range(n):
            x, wins = pool[rng.randrange(len(pool))]
            p = model.p_b(x)
            action = int(rng.random() < p)
            reward = float(wins[action])
            rollout.append((x, action, p if action else 1 - p, reward))
            same_seed.append(reward - (wins[0] + wins[1]) / 2)
        if crn:
            advantages = same_seed
        else:
            advantages = [reward - dot(model.critic, x) for x, _, _, reward in rollout]
        mean = sum(advantages) / n
        scale = sqrt(sum((a - mean) ** 2 for a in advantages) / n) or 1.0
        advantages = [(a - mean) / scale for a in advantages]
        for _ in range(epochs):
            grad_a = [0.0] * size
            grad_c = [0.0] * size
            for (x, action, old, reward), adv in zip(rollout, advantages):
                p = model.p_b(x)
                new = p if action else 1 - p
                ratio = new / max(old, 1e-8)
                clipped = (adv > 0 and ratio > 1 + clip) or (adv < 0 and ratio < 1 - clip)
                # d log pi / d logit = (action - p); entropy gradient of a Bernoulli = -logit * p(1-p).
                logit = dot(model.actor, x)
                g = (0.0 if clipped else ratio * adv * (action - p)) - entropy * logit * p * (1 - p)
                error = reward - dot(model.critic, x)
                for i, v in enumerate(x):
                    grad_a[i] += g * v
                    grad_c[i] += error * v
            for i in range(size):
                model.actor[i] += lr * grad_a[i] / n
                model.critic[i] += lr * grad_c[i] / n
    return model


def paired(left: list[bool], right: list[bool]) -> tuple[float, float]:
    diffs = [int(a) - int(b) for a, b in zip(left, right)]
    mean = sum(diffs) / len(diffs)
    variance = sum((d - mean) ** 2 for d in diffs) / max(1, len(diffs) - 1)
    return mean, sqrt(variance / len(diffs))


def experiment(args: argparse.Namespace) -> dict:
    options = Options(args.rules, args.attackers)
    train_pool = load(args.cache / "followup-train.json", args.train_seed, args.train_rounds, options)
    test = load(args.cache / "followup-eval.json", args.eval_seed, args.eval_rounds, options)
    script = [d.wins[d.script] for d in test]
    result = {"train_decisions": len(train_pool), "eval_decisions": len(test),
              "script": sum(script) / len(test), "budgets": {}}
    for budget in args.budgets:
        row = {}
        for name in ("plain", "belief"):
            pool = [(features(d, name == "belief"), d.wins) for d in train_pool]
            test_x = [features(d, name == "belief") for d in test]
            rates, picks_by_seed = [], []
            for seed in range(args.seeds):
                model = train(pool, budget, 1000 * budget + seed, lr=args.lr)
                picks = [d.wins[model.act(x)] for d, x in zip(test, test_x)]
                picks_by_seed.append(picks)
                rates.append(sum(picks) / len(test))
            mean = sum(rates) / len(rates)
            spread = sqrt(sum((r - mean) ** 2 for r in rates) / max(1, len(rates) - 1) / len(rates))
            vs_script = [paired(p, script) for p in picks_by_seed]
            row[name] = {"rates": rates, "mean": mean, "seed_se": spread,
                         "vs_script": sum(v[0] for v in vs_script) / len(vs_script),
                         "vs_script_se": sum(v[1] for v in vs_script) / len(vs_script)}
        diffs = [b - p for b, p in zip(row["belief"]["rates"], row["plain"]["rates"])]
        dmean = sum(diffs) / len(diffs)
        dse = sqrt(sum((d - dmean) ** 2 for d in diffs) / max(1, len(diffs) - 1) / len(diffs))
        row["belief_minus_plain"] = {"mean": dmean, "se": dse}
        rng = Random(budget)
        sample = [train_pool[rng.randrange(len(train_pool))] for _ in range(budget)]
        table = fit(sample, lambda d: (d.opener, d.observed))
        fixed = fit(sample, lambda d: (d.opener,))
        rates_q = site_rates(sample)
        row["table_full_info"] = sum(
            d.wins[table.get((d.opener, d.observed), fixed.get((d.opener,), 0))] for d in test
        ) / len(test)
        row["qmdp_full_info"] = sum(d.wins[qmdp(d, rates_q, fixed.get((d.opener,), 0))] for d in test) / len(test)
        result["budgets"][budget] = row
        print(
            f"{budget:>6} episodes | plain {row['plain']['mean']:.1%} (seed SE {row['plain']['seed_se']:.1%}) | "
            f"belief {row['belief']['mean']:.1%} (seed SE {row['belief']['seed_se']:.1%}) | "
            f"belief-plain {dmean:+.1%} (SE {dse:.1%}) | belief vs script {row['belief']['vs_script']:+.1%} "
            f"(SE {row['belief']['vs_script_se']:.1%}) | table* {row['table_full_info']:.1%} | "
            f"QMDP* {row['qmdp_full_info']:.1%}", flush=True,
        )
    print(f"Scripted follow-up {result['script']:.1%} on {len(test)} evaluation decisions; * = full-information reference")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", default="approach-range")
    parser.add_argument("--attackers", type=int, default=5)
    parser.add_argument("--train-seed", type=int, default=122_000_000)
    parser.add_argument("--train-rounds", type=int, default=20000)
    parser.add_argument("--eval-seed", type=int, default=123_000_000)
    parser.add_argument("--eval-rounds", type=int, default=20000)
    parser.add_argument("--budgets", type=int, nargs="+", default=[300, 1000, 3000, 10000, 30000])
    parser.add_argument("--seeds", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.2, help="chosen on tuning seeds 124M/125M")
    parser.add_argument("--cache", type=Path, default=Path("."))
    parser.add_argument("--json", type=Path, help="write the full result here")
    args = parser.parse_args()
    if abs(args.eval_seed - args.train_seed) < max(args.train_rounds, args.eval_rounds):
        parser.error("training and evaluation seed ranges must not overlap")
    args.cache.mkdir(parents=True, exist_ok=True)
    result = experiment(args)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
