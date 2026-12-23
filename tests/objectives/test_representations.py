"""What the objectives make of a representation, and how it is read and measured."""

from __future__ import annotations

from array import array
from math import log
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE, SignalTrainer
from elisa_learn.objectives import (
    Decorrelation, Invariance, LocalObjective, Objectives, VarianceFloor, measure, probabilities, variances)

from .test_objectives import TIMING, shaped

if TYPE_CHECKING:
    from elisa_learn.objectives import Representation


class CollapseTests(unittest.TestCase):
    def encode(self, **objectives: Any) -> Representation:
        """Two noisy views of the same things, encoded alike."""
        model = MultilayerGLE([DenseGLE.initialized(32, 6, 12, activation="tanh", seed=3),
                               DenseGLE.initialized(32, 12, 4, seed=4)])
        trainer = SignalTrainer(model, **TIMING, optimizer="adam")
        objectives = Objectives(invariance=Invariance(25.0), **objectives)
        generator = Random(5)
        for _ in range(300):
            things = [[generator.gauss(0, 1) for _ in range(6)] for _ in range(16)]
            views = [value + generator.gauss(0, 0.2) for _ in range(2) for thing in things for value in thing]
            rates = trainer.forward([array("f", views)])
            objectives.add(rates, trainer.signals)
            trainer.learn(0.003)
        return measure(rates)

    def test_variance_and_decorrelation_keep_a_representation_from_collapsing(self) -> None:
        collapsed = self.encode()
        kept = self.encode(variance=VarianceFloor(25.0), decorrelation=Decorrelation(1.0))
        self.assertEqual(kept.quiet_share, 0.0)
        self.assertGreater(kept.dimensions, 3.0)
        self.assertLess(kept.shared, 0.2)
        self.assertLess(collapsed.dimensions, kept.dimensions)

    def test_measures(self) -> None:
        same = array("f", [value for value in (1.0, -1.0, 2.0, 0.5) for _ in range(3)])
        found = measure(shaped(same, 4, 3))
        self.assertAlmostEqual(found.dimensions, 1.0, places=5)
        self.assertAlmostEqual(found.shared, 1.0, places=5)
        apart = measure(shaped(array("f", [1, 1, 0, 1, -1, 0, -1, 1, 0, -1, -1, 0]), 4, 3))
        self.assertAlmostEqual(apart.dimensions, 2.0, places=5)
        self.assertAlmostEqual(apart.quiet_share, 1 / 3, places=6)
        self.assertAlmostEqual(apart.shared, 0.0, places=6)


class LocalTests(unittest.TestCase):
    def test_a_step_at_a_time_separates_neurons_that_repeat_one_another(self) -> None:
        generator = Random(2)

        def learn(**wishes: Any) -> tuple[Representation, LocalObjective]:
            model = MultilayerGLE([DenseGLE.initialized(1, 4, 4, seed=3, activation="linear")])
            trainer = SignalTrainer(model, **TIMING)
            local = LocalObjective(4, rate=0.02, **wishes)
            kept = array("f")
            for step in range(6000):
                base = generator.gauss(0, 1)
                frame = array("f", [base + 0.4 * generator.gauss(0, 1) for _ in range(4)])
                rates = trainer.forward([frame])
                local.add(rates, trainer.signals)
                if step >= 5500:
                    kept.extend(rates.cast("B").cast("f"))
                trainer.learn(0.002)
            return measure(shaped(kept, 500, 4)), local

        before, _ = learn()
        after, local = learn(spread=1.0, decorrelate=1.0)
        self.assertGreater(after.dimensions, before.dimensions + 0.8)
        self.assertGreater(local.stable_rate, 0.002)

    def test_homeostasis_moves_the_mean(self) -> None:
        local = LocalObjective(2, rate=0.5, homeostasis=1.0, target=0.3)
        signals = array("f", [0.0, 0.0])
        local.add(shaped(array("f", [0.0, 1.0]), 1, 2), signals)
        self.assertGreater(signals[0], 0.0)
        self.assertLess(signals[1], 0.0)

    def test_the_stable_rate_bounds_what_settles(self) -> None:
        local = LocalObjective(2, rate=1.0, decorrelate=1.0)
        for _ in range(3):
            local.add(shaped(array("f", [1.0, 1.0]), 1, 2), array("f", [0.0, 0.0]))
        self.assertGreaterEqual(local.stable_rate, 0.0)
        with self.assertRaises(ValueError):
            LocalObjective(5, group=2)


class ReadingTests(unittest.TestCase):
    def test_scores_become_probabilities_and_spreads_variances(self) -> None:
        for own, expected in zip(probabilities([0.0, log(3.0), 5.0, 5.0], 2), (0.25, 0.75, 0.5, 0.5)):
            self.assertAlmostEqual(own, expected, places=6)
        self.assertAlmostEqual(variances([0.0], 0.5)[0], 0.5 + log(2.0), places=6)


if __name__ == "__main__":
    unittest.main()
