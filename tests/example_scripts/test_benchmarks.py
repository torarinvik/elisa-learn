"""Benchmarks that need neither a compiler nor another library run at a small size."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import unittest
from unittest.mock import patch

from benchmarks import teams, two_layer
from benchmarks.prediction import bandits
from elisa_learn.exploration import LinearBandit, ThompsonSampling, UCB


class BenchmarkTests(unittest.TestCase):
    def test_teams_are_timed_in_one_call_and_step_by_step(self) -> None:
        printed = StringIO()
        with patch.multiple(teams, SCHEDULES=1, WINDOWS=1), redirect_stdout(printed):
            digests = {teams.measure(3, form, "sgd", 0.8, False) for form in teams.FORMS}
        self.assertEqual(len(digests), 1)
        self.assertEqual(printed.getvalue().count("rows/s"), len(teams.FORMS))

    def test_two_layers_are_timed_through_the_public_and_the_native_call(self) -> None:
        printed = StringIO()
        with redirect_stdout(printed):
            two_layer.measure(2, 2, 3, 1, 1, 1e-5)
        self.assertIn("paired binding call", printed.getvalue())

    def test_batches_of_every_bandit_agree(self) -> None:
        for kind in (UCB, ThompsonSampling, LinearBandit):
            printed = StringIO()
            with self.subTest(kind=kind.__name__), redirect_stdout(printed):
                bandits.measure(kind, steps=64, arms=4, repeats=1)
            self.assertIn(kind.__name__, printed.getvalue())


if __name__ == "__main__":
    unittest.main()
