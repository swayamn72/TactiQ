import unittest
from argparse import Namespace

from matrix_game import (
    double_oracle, exploitability, fictitious_play, payoff_matrix, regret_matching, start,
)

# Rock-paper-scissors shifted to win rates: value 0.5, unique uniform equilibrium.
RPS = [[0.5, 1.0, 0.0], [0.0, 0.5, 1.0], [1.0, 0.0, 0.5]]
# Attacker (columns) has a dominant second column; defender should pick row 1.
DOMINANT = [[0.2, 0.6], [0.1, 0.4]]


class MatrixGameTests(unittest.TestCase):
    def test_solvers_find_the_rock_paper_scissors_equilibrium(self):
        for solver in (regret_matching, fictitious_play):
            defender, attacker, curve = solver(RPS, 4000, 100)
            self.assertLess(curve[-1][1], 0.02, solver.__name__)
            for p in defender + attacker:
                self.assertAlmostEqual(p, 1 / 3, delta=0.03)
        defender, attacker, history = double_oracle(RPS, 4000)
        self.assertLess(history[-1][2], 0.01)
        self.assertEqual((history[-1][0], history[-1][1]), (3, 3))

    def test_pure_saddle_point_has_zero_exploitability(self):
        self.assertAlmostEqual(exploitability(DOMINANT, [0.0, 1.0], [0.0, 1.0]), 0.0)
        self.assertGreater(exploitability(DOMINANT, [1.0, 0.0], [1.0, 0.0]), 0.0)
        defender, attacker, history = double_oracle(DOMINANT, 2000)
        self.assertAlmostEqual(history[-1][2], 0.0, places=3)
        self.assertGreater(attacker[1], 0.99)

    def test_payoff_matrix_uses_the_same_seeds_in_every_cell(self):
        args = Namespace(rules="v1", entry="Mid", clock=22, attackers=5, age=6, rounds=3)
        rates, errors = payoff_matrix(args, 104_000_000)
        self.assertEqual((len(rates), len(rates[0])), (10, 5))
        observations = {start(row, 104_000_000, args).observe() for row in range(10)}
        self.assertEqual(len(observations), 1, "the attacker must not see the layout at the start")


if __name__ == "__main__":
    unittest.main()
