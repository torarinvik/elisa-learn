"""Benchmarks that need neither a compiler nor another library run at a small size."""

from __future__ import annotations

from argparse import Namespace
from contextlib import redirect_stdout
from io import StringIO
import unittest

from benchmarks import flat_routes, two_layer
from benchmarks.prediction import bandits
from elisa_learn.exploration import LinearBandit, ThompsonSampling, UCB


class BenchmarkTests(unittest.TestCase):
    def test_route_layouts_are_compared_without_a_cpu_budget(self) -> None:
        printed = StringIO()
        with redirect_stdout(printed):
            flat_routes.measure_layouts(Namespace(accumulate=False, optimizer="adam"), ("flat", "separate"), None)
        self.assertIn("512 experts, layout=separate", printed.getvalue())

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
