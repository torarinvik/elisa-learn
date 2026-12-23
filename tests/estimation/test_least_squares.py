"""Least squares of least norm against solutions known by construction."""

from __future__ import annotations

from random import Random
import unittest

from elisa_learn.estimation import least_squares


def product(left: list[list[float]], right: list[list[float]]) -> list[list[float]]:
    return [[sum(a * b for a, b in zip(row, column)) for column in zip(*right)] for row in left]


class LeastSquaresTest(unittest.TestCase):
    def assertRowsAlmostEqual(self, found: list[list[float]], expected: list[list[float]], places: int = 10) -> None:
        self.assertEqual(len(found), len(expected))
        for row, wanted in zip(found, expected):
            for value, target in zip(row, wanted, strict=True):
                self.assertAlmostEqual(value, target, places=places)

    def test_recovers_the_map_behind_consistent_targets(self) -> None:
        rng = Random(3)
        for rows, columns, outputs in [(5, 3, 2), (8, 1, 1), (4, 4, 3)]:
            design = [[rng.gauss(0.0, 1.0) for _ in range(columns)] for _ in range(rows)]
            truth = [[rng.gauss(0.0, 1.0) for _ in range(outputs)] for _ in range(columns)]
            solution, rank = least_squares(design, product(design, truth))
            self.assertEqual(rank, columns)
            self.assertRowsAlmostEqual(solution, truth)

    def test_minimises_the_error_of_inconsistent_targets(self) -> None:
        rng = Random(5)
        design = [[rng.gauss(0.0, 1.0) for _ in range(3)] for _ in range(9)]
        targets = [[rng.gauss(0.0, 1.0)] for _ in range(9)]
        solution, _ = least_squares(design, targets)
        error = [[found[0] - wanted[0]] for found, wanted in zip(product(design, solution), targets)]
        # At the least error, the error is orthogonal to every column of the design.
        self.assertRowsAlmostEqual(product(list(map(list, zip(*design))), error), [[0.0]] * 3)

    def test_shares_an_undetermined_direction_evenly(self) -> None:
        solution, rank = least_squares([[1.0, 1.0], [2.0, 2.0]], [[2.0], [4.0]])
        self.assertEqual(rank, 1)
        self.assertRowsAlmostEqual(solution, [[1.0], [1.0]])
        # A wide design of rank two: four unknowns, three equations, the third the sum of the first two.
        design = [[1.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 1.0], [1.0, 1.0, 1.0, 1.0]]
        solution, rank = least_squares(design, [[2.0], [4.0], [6.0]])
        self.assertEqual(rank, 2)
        self.assertRowsAlmostEqual(solution, [[1.0], [2.0], [1.0], [2.0]])

    def test_leaves_columns_of_nought_and_cut_directions_at_nought(self) -> None:
        solution, rank = least_squares([[0.0, 2.0], [0.0, 4.0], [0.0, 0.0]], [[1.0], [2.0], [5.0]])
        self.assertEqual(rank, 1)
        self.assertRowsAlmostEqual(solution, [[0.0], [0.5]])
        design = [[1.0, 0.0], [0.0, 1e-9]]
        self.assertEqual(least_squares(design, [[1.0], [1.0]])[1], 2)
        solution, rank = least_squares(design, [[1.0], [1.0]], cutoff=1e-6)
        self.assertEqual(rank, 1)
        self.assertRowsAlmostEqual(solution, [[1.0], [0.0]])
        self.assertRowsAlmostEqual(least_squares([[3.0, 4.0]], [[5.0]])[0], [[0.6], [0.8]])

    def test_refuses_shapes_that_do_not_fit(self) -> None:
        for design, targets in [([], []), ([[1.0], [2.0, 3.0]], [[1.0], [2.0]]), ([[1.0]], [[1.0], [2.0]])]:
            with self.assertRaises(ValueError):
                least_squares(design, targets)
        with self.assertRaises(ValueError):
            least_squares([[1.0]], [[1.0]], cutoff=-1.0)


if __name__ == "__main__":
    unittest.main()
