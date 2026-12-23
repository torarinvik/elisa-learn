"""On Metal a thread that sums alone loads sixteen values before adding any; it still adds them in order."""

from __future__ import annotations

from array import array
from math import isclose
import os
from random import Random
from typing import TYPE_CHECKING
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from collections.abc import Iterable


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# Twenty-one samples and sixty-three squared errors leave a short run after the last sixteen.
BATCH, INPUTS, OUTPUTS, ETA = 21, 7, 3, .2


def single(value: float) -> float:
    """`value` rounded to single precision."""
    return array("f", [value])[0]


def in_order(values: Iterable[float]) -> float:
    """The single precision sum of `values`, added one after another."""
    total = 0.
    for value in values:
        total = single(total + value)
    return total


@unittest.skipUnless(DEVICE == "metal", "Metal threads load ahead")
class LoneSumTests(unittest.TestCase):
    def setUp(self) -> None:
        random = Random(3)
        self.weights = [single(random.uniform(-.5, .5)) for _ in range(INPUTS * OUTPUTS)]
        self.bias = [single(random.uniform(-.5, .5)) for _ in range(OUTPUTS)]
        self.inputs = [[single(random.uniform(-1, 1)) for _ in range(INPUTS)] for _ in range(BATCH)]
        self.targets = [[single(random.uniform(-1, 1)) for _ in range(OUTPUTS)] for _ in range(BATCH)]
        self.network = MultilayerGLE([DenseGLE(BATCH, INPUTS, OUTPUTS, self.weights, bias=self.bias)], device=DEVICE)
        self.loss = self.network.train([self.inputs], [self.targets], dt=.1, tau_m=.4, tau_r=.3, eta=ETA)
        self.layer = self.network.layers[0]

    def test_the_loss_adds_every_squared_error_in_order(self) -> None:
        rates = self.layer.rates
        squares = [single(single(target - rates[sample * OUTPUTS + output]) ** 2)
                   for sample, row in enumerate(self.targets) for output, target in enumerate(row)]
        self.assertEqual(self.loss, single(in_order(squares) / len(squares)))

    def test_each_bias_adds_its_samples_errors_in_order(self) -> None:
        errors = self.layer.errors
        for output in range(OUTPUTS):
            gradient = in_order(errors[sample * OUTPUTS + output] for sample in range(BATCH))
            step = single(single(single(ETA) * gradient) / BATCH)
            self.assertEqual(self.layer.bias[output], single(self.bias[output] + step), output)

    def test_each_weight_adds_every_samples_product(self) -> None:
        errors = self.layer.errors
        for output in range(OUTPUTS):
            for feature in range(INPUTS):
                gradient = sum(errors[sample * OUTPUTS + output] * self.inputs[sample][feature]
                               for sample in range(BATCH))
                expected = self.weights[output * INPUTS + feature] + ETA * gradient / BATCH
                self.assertTrue(isclose(self.layer.weights[output * INPUTS + feature], expected,
                                        rel_tol=1e-5, abs_tol=1e-7), (output, feature))


if __name__ == "__main__":
    unittest.main()
