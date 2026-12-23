"""A GPU trains a large network phase by phase whatever each layer's activation, as long as no layer is softmax.

Phase timing only reports times for a network trained that way, so a time
for every phase shows the path was taken, and the CPU's result shows what
it must compute.
"""

from __future__ import annotations

from math import isclose
import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest
from unittest import mock

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Device


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BATCH, STEPS = 32, 3
# The first layer's forward pass alone is large enough for the phases to become matrix multiplies.
WIDTHS = (256, 128, 24, 20, 16, 12, 8, 4)
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic", "relu", "leaky_relu", "elu", "softplus", "linear")
OPTIONS: dict[str, Any] = dict(dt=.1, tau_m=.5, tau_r=.3, eta=.01)


def matrix(random: Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]


def network(device: Device) -> MultilayerGLE:
    random = Random(5)
    return MultilayerGLE([DenseGLE(BATCH, inputs, outputs, matrix(random, outputs, inputs, .2), activation=activation)
                          for (inputs, outputs), activation in zip(zip(WIDTHS, WIDTHS[1:]), ACTIVATIONS)],
                         device=device)


def frames(seed: int, width: int) -> list[list[list[float]]]:
    random = Random(seed)
    return [matrix(random, BATCH, width, 1.) for _ in range(STEPS)]


@unittest.skipIf(DEVICE == "cpu", "the CPU has no phases to time")
class MatrixPhaseTests(unittest.TestCase):
    def setUp(self) -> None:
        self.inputs, self.targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])
        self.expect(OPTIONS)

    def expect(self, options: dict[str, Any]) -> None:
        self.expected = network("cpu")
        self.expected_loss = self.expected.train(self.inputs, self.targets, **options)

    def assert_matches_the_cpu(self, trained: MultilayerGLE, loss: float) -> None:
        self.assertTrue(isclose(loss, self.expected_loss, rel_tol=1e-4, abs_tol=1e-7))
        for position, (layer, expected) in enumerate(zip(trained.layers, self.expected.layers)):
            for part in ("weights", "bias", "rates", "errors"):
                for index, (value, wanted) in enumerate(zip(getattr(layer, part), getattr(expected, part))):
                    self.assertTrue(isclose(value, wanted, rel_tol=1e-3, abs_tol=1e-5), (position, part, index))

    def test_every_activation_but_softmax_trains_as_the_cpu_does(self) -> None:
        trained = network(DEVICE)
        self.assert_matches_the_cpu(trained, trained.train(self.inputs, self.targets, **OPTIONS))

    def test_phase_timing_covers_every_activation_but_softmax(self) -> None:
        trained = network(DEVICE)
        with mock.patch.dict(os.environ, {"ELISA_GPU_PROFILE": "1"}):
            loss = trained.train(self.inputs, self.targets, **OPTIONS)
        self.assertTrue(all(seconds > 0 for seconds in trained.device_metrics["phase_seconds"]))
        self.assert_matches_the_cpu(trained, loss)

    def test_layers_that_keep_moments_train_as_the_cpu_does(self) -> None:
        descent: dict[str, Any]
        for descent in (dict(momentum=.9), dict(momentum=.9, nesterov=True), dict(optimizer="adam"),
                        dict(momentum=.8, weight_decay=.2)):
            with self.subTest(descent=descent):
                options: dict[str, Any] = dict(OPTIONS, **descent)
                self.expect(options)
                trained = network(DEVICE)
                with mock.patch.dict(os.environ, {"ELISA_GPU_PROFILE": "1"}):
                    loss = trained.train(self.inputs, self.targets, **options)
                self.assertTrue(all(seconds > 0 for seconds in trained.device_metrics["phase_seconds"]))
                self.assert_matches_the_cpu(trained, loss)
                for layer, expected in zip(trained.layers, self.expected.layers):
                    for part in ("velocity", "second_moment"):
                        self.assertEqual(len(getattr(layer, part)), len(getattr(expected, part)))
                        for value, wanted in zip(getattr(layer, part), getattr(expected, part)):
                            self.assertTrue(isclose(value, wanted, rel_tol=1e-3, abs_tol=1e-5), part)


if __name__ == "__main__":
    unittest.main()
