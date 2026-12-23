"""The estimators against the C library, on the same numbers. Run it with `make test-library`."""

from __future__ import annotations

import unittest
from array import array
from collections.abc import Iterable
from ctypes import (
    CDLL,
    Structure,
    byref,
    c_char,
    c_double,
    c_size_t,
    c_uint32,
    c_uint64,
)
from pathlib import Path
from random import Random
from typing import Any, ClassVar

import elisa_learn
from elisa_learn.estimation import (
    CategoricalFilter,
    ChangeDetector,
    KalmanFilter,
    MixtureEstimator,
    NoiseEstimate,
    ParticleFilter,
    ParticleWalk,
)
from elisa_learn.estimation._uncertainty import Calibration

LIBRARY = next(Path(elisa_learn.__file__).parent.glob("_library.*"), None)
STEPS, SIZE, WIDTH = 40, 3, 2


class Rule(Structure):
    _fields_: ClassVar = [(name, c_double) for name in ("rate", "settle", "slack", "limit", "spike")]


def flat(rows: Iterable[Iterable[float]]) -> array[float]:
    return array("d", (value for row in rows for value in row))


@unittest.skipUnless(LIBRARY, "run make library")
class EstimationTest(unittest.TestCase):
    def setUp(self) -> None:
        self.library = CDLL(str(LIBRARY))
        self.library.elisa_learn_kalman_record.restype = c_uint64
        self.draw = Random(6)

    def call(self, name: str, *values: Any) -> None:
        """Lend every array as a pointer and a length, and pass the rest as it is."""
        parts: list[Any] = []
        for value in values:
            if isinstance(value, array):
                parts += (byref(c_char.from_buffer(value)) if value else None, c_size_t(len(value)))
            else:
                parts.append(value)
        self.assertEqual(getattr(self.library, f"elisa_learn_{name}")(*parts), 0, name)

    def normal(self, count: int, scale: float = 1.0) -> array[float]:
        return array("d", (self.draw.gauss(0, scale) for _ in range(count)))

    def shares(self, count: int) -> list[float]:
        weights = [self.draw.random() for _ in range(count)]
        return [weight / sum(weights) for weight in weights]

    def test_situations(self) -> None:
        transition, chances = [self.shares(3) for _ in range(3)], [self.shares(4) for _ in range(3)]
        model, belief, score = CategoricalFilter(transition, chances), array("d", [1 / 3] * 3), array("d", [0.0])
        for _ in range(STEPS):
            steps, seen = self.draw.randint(0, 3), self.draw.randrange(4)
            model.predict(dt=steps)
            self.call("situation_advance", belief, flat(transition), c_uint64(steps))
            found = model.correct(seen)
            self.call("situation_observe", belief, flat(chances), c_uint64(4), c_uint64(seen), score)
            self.assertEqual((found, *model.belief().probabilities), (score[0], *belief))
        observed = [self.draw.choice((None, 0, 1, 2, 3)) for _ in range(STEPS)]
        rows = array("d", bytes(8 * 3 * STEPS))
        self.call("situation_smooth", array("d", [1 / 3] * 3), flat(transition), flat(chances),
                  array("I", (0 if seen is None else seen + 1 for seen in observed)), rows)
        self.assertEqual(flat(model.smooth(observed)), rows)

    def test_lines(self) -> None:
        def rows(height: int, width: int) -> list[array]:
            return [self.normal(width, 0.5) for _ in range(height)]

        transition, observation, control = rows(SIZE, SIZE), rows(WIDTH, SIZE), rows(SIZE, 1)
        model = KalmanFilter(transition, observation, mean=[0.0] * SIZE, covariance=[1.0] * SIZE, noise=[0.1] * SIZE,
                             observation_noise=[0.2] * WIDTH, control=control)
        noise, doubt = (array("d", (value * (row == column) for row in range(size) for column in range(size)))
                        for value, size in ((0.1, SIZE), (0.2, WIDTH)))
        start = array("d", [0.0] * SIZE + [float(row == column) for row in range(SIZE) for column in range(SIZE)])
        stepped, belief, score = start[:], start[:], array("d", [0.0])
        actions, readings, scores = self.normal(STEPS), self.normal(STEPS * WIDTH), array("d", bytes(8 * STEPS))
        readings[5] = float("nan")
        found = array("d")
        for step in range(STEPS):
            reading, action = readings[step * WIDTH:(step + 1) * WIDTH], actions[step:step + 1]
            model.predict(action)
            self.call("kalman_predict", stepped, flat(transition), noise, flat(control), action)
            found.append(model.correct(reading))
            self.call("kalman_correct", stepped, flat(observation), doubt, reading, score)
            self.assertEqual(found[-1], score[0])
        record = array("d", bytes(8 * self.library.elisa_learn_kalman_record(c_uint64(SIZE), c_uint64(STEPS))))
        self.call("kalman_filter", belief, flat(transition), noise, flat(observation), doubt, flat(control), actions,
                  readings, scores, record)
        last = model.belief()
        self.assertEqual(array("d", last.mean) + flat(last.covariance), stepped)
        self.assertEqual((belief, scores), (stepped, found))
        means, covariances = array("d", bytes(8 * (STEPS + 1) * SIZE)), array("d", bytes(8 * (STEPS + 1) * SIZE**2))
        self.call("kalman_smooth", belief, flat(transition), record, means, covariances)
        smoothed = model.smooth()
        self.assertEqual(flat(one.mean for one in smoothed), means)
        self.assertEqual(flat(row for one in smoothed for row in one.covariance), covariances)

    def test_guesses(self) -> None:
        guesses, count = self.normal(30), 30
        walk, weights = ParticleWalk(guesses, variance=0.3), array("d", [1 / count]) * count
        increments, readings = self.normal(STEPS * count, 0.1), self.normal(STEPS)
        draws, scores = array("d", (self.draw.random() for _ in range(STEPS))), array("d", bytes(8 * STEPS))
        found = scores[:]
        walk.filter_into(increments, readings, draws, scores)
        self.call("particle_walk", guesses, weights, increments, readings, draws, c_double(0.3), c_double(0.5), found)
        self.assertEqual((found, walk.guesses), (scores, tuple(zip(guesses, weights))))

        cloud = ParticleFilter([self.normal(2) for _ in range(count)], None, lambda reading, guess: -(guess[0] - reading)**2)
        cloud.correct(0.5)
        mean, variance = array("d", bytes(16)), array("d", bytes(16))
        states, weights = zip(*cloud.guesses)
        self.call("belief_pool", flat(states), array("d"), array("d", weights), mean, variance)
        self.assertEqual(cloud.belief()[:2], (tuple(mean), tuple(variance)))
        middle = sum(weight * state[0] for state, weight in cloud.guesses)
        self.assertAlmostEqual(mean[0], middle)
        self.assertAlmostEqual(variance[0], sum(weight * (state[0] - middle)**2 for state, weight in cloud.guesses))

    def test_trust(self) -> None:
        trust, likelihoods, scores = array("d", [0.2, 0.3, 0.5]), self.normal(3 * STEPS), array("d", bytes(8 * STEPS))
        model, found = MixtureEstimator([None] * 3, prior=trust, switch=0.05), scores[:]
        model.combine_into(likelihoods, scores)
        self.call("trust_combine", trust, c_double(0.05), likelihoods, found)
        self.assertEqual((model.trust, scores), (tuple(trust), found))

    def test_watching(self) -> None:
        noise, watch, calibration = NoiseEstimate(2, rate=0.1), ChangeDetector(2), Calibration(rate=0.05)
        known, watched, calibrated = array("d", bytes(48)), array("d", bytes(128)), array("d", bytes(32))
        self.call("calibration_begin", calibrated, c_double(0.05))
        rule, settled = Rule(0.005, 50, 0.5, 10, 3), 0
        for step in range(STEPS):
            values = array("f", self.normal(20, 1.0 if step < 20 else 4.0))
            noise.observe(values)
            self.call("noise_observe", known, values, c_double(0.1))
            self.assertEqual(noise.mean + noise.variance + noise.count, known)
            changed, row = array("I", bytes(8)), c_uint64()
            change = watch.observe(values)
            self.call("changes_watch", watched, values, byref(rule), changed, byref(row), c_size_t(1))
            self.assertEqual(0 if change is None else change.row + 1, row.value)
            settled += change is not None
            variance, miss = self.draw.random(), self.draw.gauss(0, 1)
            calibration.observe(variance, miss)
            self.call("calibration_observe", calibrated, c_double(variance), c_double(miss))
            self.assertEqual((calibration.scale, calibration.coverage, calibration.count), tuple(calibrated[:3]))
        self.assertGreater(settled, 0)
        trust = array("f", bytes(8))
        self.call("noise_precision", known, c_double(1e-3), c_uint32(1), trust)
        self.assertEqual(noise.precision(), trust)


if __name__ == "__main__":
    unittest.main()
