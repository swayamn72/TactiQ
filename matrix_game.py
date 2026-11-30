"""Normal-form layout-versus-call game, its equilibrium, and exploitability curves.

The defender secretly picks a layout, the attacker picks a first call without
seeing it, and each payoff is the attacker's simulated win rate. At the start
of these rounds the attacker observation does not depend on the layout, so
this is a genuine simultaneous-move zero-sum game. All cells use the same
seeds (common random numbers).

The script solves the game with regret matching (RM+), fictitious play and a
double-oracle loop (PSRO with exact best responses), all in pure Python. With
scipy installed, `--lp` adds an exact linear-programming solution as a check.
Exploitability (NashConv) is the total amount both players could gain by
switching to a best response; it is zero at an equilibrium.
"""

import argparse
import json
from dataclasses import asdict, dataclass
from math import sqrt
from pathlib import Path
from typing import Callable

from map_curriculum import BROAD_LAYOUTS, start_map_round
from round_review import BRANCHES, review
from rules import RULES, arena_for
from tactiq import Round

Matrix = list[list[float]]
Strategy = list[float]


# ---------------------------------------------------------------------------
# Building the payoff matrix


def start(layout_index: int, seed: int, args: argparse.Namespace) -> Round:
    game = start_map_round(BROAD_LAYOUTS[layout_index], seed, args.clock, args.entry, args.age)
    game.arena = arena_for(args.rules)
    for index, player in enumerate(game.attackers):
        player.alive = index < args.attackers
    return game


def payoff_matrix(args: argparse.Namespace, first_seed: int) -> tuple[Matrix, Matrix]:
    """Win rates and their standard errors, rows = layouts, columns = calls."""
    rates, errors = [], []
    for row in range(len(BROAD_LAYOUTS)):
        rate_row, error_row = [], []
        for call in BRANCHES.values():
            wins = sum(
                review(start(row, seed, args), call)[-1].winner == "Attackers"
                for seed in range(first_seed, first_seed + args.rounds)
            )
            rate = wins / args.rounds
            rate_row.append(rate)
            error_row.append(sqrt(rate * (1 - rate) / args.rounds))
        rates.append(rate_row)
        errors.append(error_row)
    return rates, errors


# ---------------------------------------------------------------------------
# Game-theory helpers. The attacker (columns) maximizes, the defender (rows) minimizes.


def column_values(matrix: Matrix, defender: Strategy) -> list[float]:
    return [sum(defender[i] * matrix[i][j] for i in range(len(matrix))) for j in range(len(matrix[0]))]


def row_values(matrix: Matrix, attacker: Strategy) -> list[float]:
    return [sum(attacker[j] * row[j] for j in range(len(row))) for row in matrix]


def exploitability(matrix: Matrix, defender: Strategy, attacker: Strategy) -> float:
    """NashConv: best-response value against the defender minus best-response value against the attacker."""
    return max(column_values(matrix, defender)) - min(row_values(matrix, attacker))


def normalize(weights: list[float]) -> Strategy:
    total = sum(weights)
    return [w / total for w in weights] if total > 0 else [1 / len(weights)] * len(weights)


def regret_matching(matrix: Matrix, iterations: int, record_every: int = 1) -> tuple[Strategy, Strategy, list]:
    """Alternating RM+ with linearly weighted averages; returns average strategies and a curve."""
    rows, cols = len(matrix), len(matrix[0])
    row_regret, col_regret = [0.0] * rows, [0.0] * cols
    row_sum, col_sum = [0.0] * rows, [0.0] * cols
    curve = []
    for t in range(1, iterations + 1):
        attacker = normalize(col_regret)
        values = row_values(matrix, attacker)
        defender = normalize(row_regret)
        expected = sum(d * v for d, v in zip(defender, values))
        row_regret = [max(0.0, r + expected - v) for r, v in zip(row_regret, values)]
        defender = normalize(row_regret)
        values = column_values(matrix, defender)
        expected = sum(a * v for a, v in zip(attacker, values))
        col_regret = [max(0.0, r + v - expected) for r, v in zip(col_regret, values)]
        row_sum = [s + t * d for s, d in zip(row_sum, defender)]
        col_sum = [s + t * a for s, a in zip(col_sum, attacker)]
        if t % record_every == 0 or t == iterations:
            curve.append((t, exploitability(matrix, normalize(row_sum), normalize(col_sum))))
    return normalize(row_sum), normalize(col_sum), curve


def fictitious_play(matrix: Matrix, iterations: int, record_every: int = 1) -> tuple[Strategy, Strategy, list]:
    rows, cols = len(matrix), len(matrix[0])
    row_count, col_count = [0.0] * rows, [0.0] * cols
    row_count[0], col_count[0] = 1.0, 1.0
    curve = []
    for t in range(1, iterations + 1):
        defender, attacker = normalize(row_count), normalize(col_count)
        best_col = max(range(cols), key=column_values(matrix, defender).__getitem__)
        best_row = min(range(rows), key=row_values(matrix, attacker).__getitem__)
        col_count[best_col] += 1
        row_count[best_row] += 1
        if t % record_every == 0 or t == iterations:
            curve.append((t, exploitability(matrix, normalize(row_count), normalize(col_count))))
    return normalize(row_count), normalize(col_count), curve


def submatrix(matrix: Matrix, rows: list[int], cols: list[int]) -> Matrix:
    return [[matrix[i][j] for j in cols] for i in rows]


def double_oracle(matrix: Matrix, inner_iterations: int = 20000) -> tuple[Strategy, Strategy, list]:
    """PSRO with an exact best-response oracle, starting from one layout and one call."""
    rows, cols = [0], [0]
    history = []
    while True:
        defender_sub, attacker_sub, _ = regret_matching(submatrix(matrix, rows, cols), inner_iterations, inner_iterations)
        defender = [0.0] * len(matrix)
        attacker = [0.0] * len(matrix[0])
        for i, p in zip(rows, defender_sub):
            defender[i] = p
        for j, p in zip(cols, attacker_sub):
            attacker[j] = p
        history.append((len(rows), len(cols), exploitability(matrix, defender, attacker)))
        best_col = max(range(len(matrix[0])), key=column_values(matrix, defender).__getitem__)
        best_row = min(range(len(matrix)), key=row_values(matrix, attacker).__getitem__)
        added = False
        if best_col not in cols:
            cols.append(best_col)
            added = True
        if best_row not in rows:
            rows.append(best_row)
            added = True
        if not added:
            return defender, attacker, history


def linear_program(matrix: Matrix) -> tuple[float, Strategy, Strategy] | None:
    """Exact solution via scipy, or None when scipy is unavailable."""
    try:
        from scipy.optimize import linprog
    except ImportError:
        return None
    rows, cols = len(matrix), len(matrix[0])
    # Attacker: maximize v subject to M y >= v for every row, sum y = 1.
    attack = linprog(
        [0.0] * cols + [-1.0],
        A_ub=[[-matrix[i][j] for j in range(cols)] + [1.0] for i in range(rows)], b_ub=[0.0] * rows,
        A_eq=[[1.0] * cols + [0.0]], b_eq=[1.0], bounds=[(0, None)] * cols + [(None, None)],
    )
    defend = linprog(
        [0.0] * rows + [1.0],
        A_ub=[[matrix[i][j] for i in range(rows)] + [-1.0] for j in range(cols)], b_ub=[0.0] * cols,
        A_eq=[[1.0] * rows + [0.0]], b_eq=[1.0], bounds=[(0, None)] * rows + [(None, None)],
    )
    return -attack.fun, list(defend.x[:rows]), list(attack.x[:cols])


# ---------------------------------------------------------------------------
# Report


@dataclass
class GameReport:
    rules: str
    entry: str
    clock: int
    attackers: int
    age: int
    rounds: int
    first_seed: int
    layouts: list[str]
    calls: list[str]
    payoffs: Matrix
    standard_errors: Matrix
    game_value: float
    defender_equilibrium: Strategy
    attacker_equilibrium: Strategy
    exploitability_final: float
    pure_call_exploitability: dict[str, float]
    regret_matching_curve: list
    fictitious_play_curve: list
    double_oracle_history: list
    lp: dict | None


def solve(matrix: Matrix, iterations: int) -> dict:
    defender, attacker, rm_curve = regret_matching(matrix, iterations, max(1, iterations // 50))
    _, _, fp_curve = fictitious_play(matrix, iterations, max(1, iterations // 50))
    _, _, do_history = double_oracle(matrix)
    value = sum(defender[i] * matrix[i][j] * attacker[j] for i in range(len(matrix)) for j in range(len(matrix[0])))
    lp = linear_program(matrix)
    return {
        "defender": defender, "attacker": attacker, "value": value,
        "rm": rm_curve, "fp": fp_curve, "do": do_history,
        "lp": None if lp is None else {"value": lp[0], "defender": lp[1], "attacker": lp[2]},
    }


def build(args: argparse.Namespace, first_seed: int) -> GameReport:
    matrix, errors = payoff_matrix(args, first_seed)
    solution = solve(matrix, args.iterations)
    worst = row_values(matrix, solution["attacker"])
    value = min(worst)
    pure = {
        name: value - min(matrix[i][j] for i in range(len(matrix)))
        for j, name in enumerate(BRANCHES)
    }
    return GameReport(
        args.rules, args.entry, args.clock, args.attackers, args.age, args.rounds, first_seed,
        [layout.name for layout in BROAD_LAYOUTS], list(BRANCHES), matrix, errors,
        solution["value"], solution["defender"], solution["attacker"],
        exploitability(matrix, solution["defender"], solution["attacker"]),
        pure, solution["rm"], solution["fp"], solution["do"], solution["lp"],
    )


def display(report: GameReport) -> None:
    print(
        f"Rules {report.rules}: {report.attackers} attackers at {report.entry}, {report.clock} ticks left, "
        f"{report.rounds} seeds per cell from {report.first_seed}"
    )
    header = "".join(f"{call:>13}" for call in report.calls)
    print(f"{'layout':<20}{header}")
    for name, row in zip(report.layouts, report.payoffs):
        print(f"{name:<20}" + "".join(f"{rate:>13.1%}" for rate in row))
    print(f"Game value (attacker win rate at equilibrium): {report.game_value:.1%}")
    print("Attacker mix: " + ", ".join(
        f"{call} {p:.0%}" for call, p in zip(report.calls, report.attacker_equilibrium) if p >= 0.005
    ))
    print("Defender mix: " + ", ".join(
        f"{name} {p:.0%}" for name, p in zip(report.layouts, report.defender_equilibrium) if p >= 0.005
    ))
    print(f"Exploitability of the final mix: {report.exploitability_final:.2%}")
    print("How far a defender best response pushes each pure call below the game value:")
    for call, gap in report.pure_call_exploitability.items():
        print(f"  {call:<12} {gap:.1%}")
    rm, fp = report.regret_matching_curve, report.fictitious_play_curve
    print(f"Regret matching exploitability: {rm[0][1]:.2%} at t={rm[0][0]} -> {rm[-1][1]:.3%} at t={rm[-1][0]}")
    print(f"Fictitious play exploitability: {fp[0][1]:.2%} at t={fp[0][0]} -> {fp[-1][1]:.3%} at t={fp[-1][0]}")
    print("Double oracle (layouts, calls, exploitability): " + ", ".join(
        f"({r}, {c}, {e:.2%})" for r, c, e in report.double_oracle_history
    ))
    if report.lp:
        print(f"LP check: value {report.lp['value']:.2%}")


def plot(reports: list[GameReport], path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6.4, 4))
    for report, style in zip(reports, ("-", "--")):
        for name, curve in (("Regret matching (RM+)", report.regret_matching_curve),
                            ("Fictitious play", report.fictitious_play_curve)):
            axis.plot([t for t, _ in curve], [max(e, 1e-6) for _, e in curve], style,
                      label=f"{name}, seeds {report.first_seed}")
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_xlabel("Iterations")
    axis.set_ylabel("Exploitability (NashConv)")
    axis.set_title(f"Layout vs call game, {reports[0].entry}, {reports[0].clock} ticks")
    axis.legend(fontsize=7)
    figure.tight_layout()
    figure.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rules", choices=tuple(RULES), default="v1")
    parser.add_argument("--entry", default="Mid")
    parser.add_argument("--clock", type=int, default=22)
    parser.add_argument("--attackers", type=int, default=5, choices=range(1, 6))
    parser.add_argument("--age", type=int, default=6)
    parser.add_argument("--rounds", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=102_000_000)
    parser.add_argument("--replicate-seed", type=int, help="second, disjoint seed batch for a stability check")
    parser.add_argument("--iterations", type=int, default=20000)
    parser.add_argument("--json", type=Path, help="write the full report(s) to this file")
    parser.add_argument("--plot", type=Path, help="write an exploitability chart (needs matplotlib)")
    args = parser.parse_args()
    if args.rounds < 1 or args.iterations < 1:
        parser.error("--rounds and --iterations must be positive")
    if args.replicate_seed is not None and abs(args.replicate_seed - args.seed) < args.rounds:
        parser.error("the replicate seed range must not overlap the first")
    reports = [build(args, args.seed)]
    if args.replicate_seed is not None:
        reports.append(build(args, args.replicate_seed))
    for report in reports:
        display(report)
        print()
    if len(reports) == 2:
        first, second = reports
        print(f"Replication: game value {first.game_value:.1%} vs {second.game_value:.1%}")
        cross = min(row_values(second.payoffs, first.attacker_equilibrium))
        print(f"Batch-1 attacker mix guarantees {cross:.1%} on batch 2 (batch-2 value {second.game_value:.1%})")
    if args.json:
        args.json.write_text(json.dumps([asdict(r) for r in reports], indent=2) + "\n", encoding="utf-8")
    if args.plot:
        plot(reports, args.plot)


if __name__ == "__main__":
    main()
