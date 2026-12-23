"""Layers with sixteen outputs or more sum their drives by input, from a transposed copy of their weights."""

from __future__ import annotations

from array import array
from math import isclose
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics


SETTINGS: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}


class TransposedCopyTests(unittest.TestCase):
    def test_first_step_rates_follow_the_weights_whatever_the_tile_edges(self) -> None:
        # Neither count a multiple of the sixteen-wide tiles the copy is made in.
        for inputs, outputs in ((37, 21), (64, 33), (16, 16)):
            with self.subTest(inputs=inputs, outputs=outputs):
                random = Random(inputs * outputs)
                weights = [random.uniform(-.5, .5) for _ in range(inputs * outputs)]
                bias = [random.uniform(-.5, .5) for _ in range(outputs)]
                samples = [[random.uniform(-1, 1) for _ in range(inputs)] for _ in range(3)]
                network = MultilayerGLE([DenseGLE(3, inputs, outputs, weights, bias=bias)], device="cpu")
                network.run([samples], [[[0.] * outputs] * 3], eta=0., **SETTINGS)
                # From rest, one step leaves a linear layer's rates at tau_r / tau_m of its drives.
                scale = SETTINGS["tau_r"] / SETTINGS["tau_m"]
                rates = network.layers[0].rates
                for sample, row in enumerate(samples):
                    for output in range(outputs):
                        drive = bias[output] + sum(weights[output * inputs + feature] * row[feature]
                                                   for feature in range(inputs))
                        self.assertTrue(isclose(rates[sample * outputs + output], scale * drive,
                                                rel_tol=1e-5, abs_tol=1e-6), (sample, output))


def single(value: float) -> float:
    """`value` rounded to single precision."""
    return array("f", [value])[0]


class NarrowLayerTests(unittest.TestCase):
    def test_a_narrow_layer_rounds_each_product_before_adding_it(self) -> None:
        """Fewer than sixteen outputs: by input once there are many inputs, over each row when there are few."""
        # Four samples go together and two alone; unit time constants leave each rate at its drive after one step.
        settings: dict[str, Any]
        batch, settings = 6, dict(dt=.1, tau_m=1., tau_r=1.)
        for inputs, outputs in ((300, 10), (70, 1), (64, 15), (53, 10)):
            with self.subTest(inputs=inputs, outputs=outputs):
                random = Random(inputs + outputs)
                weights = [single(random.uniform(-.5, .5)) for _ in range(inputs * outputs)]
                bias = [single(random.uniform(-.5, .5)) for _ in range(outputs)]
                samples = [[single(random.uniform(-1, 1)) for _ in range(inputs)] for _ in range(batch)]
                network = MultilayerGLE([DenseGLE(batch, inputs, outputs, weights, bias=bias)], device="cpu")
                network.run([samples], [[[0.] * outputs] * batch], eta=0., **settings)
                rates = network.layers[0].rates
                for sample, row in enumerate(samples):
                    for output in range(outputs):
                        drive = bias[output]
                        for feature in range(inputs):
                            drive = single(drive + single(weights[output * inputs + feature] * row[feature]))
                        self.assertEqual(rates[sample * outputs + output], drive, (sample, output))


if __name__ == "__main__":
    unittest.main()
