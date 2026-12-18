"""A GPU trains one network with a wide layer as matrix multiplies even at a small batch.

The layer's weights alone make the matrix path the faster one, so a network
of two samples takes it too. Phase timing always takes that path, so a run
that allocates what a timed run allocates took it, and the CPU's result
shows what it must compute.
"""
from math import isclose
import os
from random import Random
import unittest
from unittest import mock

from elisa_learn import DenseGLE, MultilayerGLE


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BATCH, STEPS = 2, 4
# The first layer's weights reach the matrix path's weight threshold; its forward pass stays far below the other one.
WIDTHS = (128, 160, 8)
OPTIONS = dict(dt=.1, tau_m=.5, tau_r=.3, eta=.01)
DESCENTS = (dict(), dict(momentum=.9), dict(optimizer="adam"))


def network(device):
    random = Random(9)
    return MultilayerGLE([DenseGLE(BATCH, inputs, outputs,
                                   [random.uniform(-.1, .1) for _ in range(inputs * outputs)], activation=activation)
                          for (inputs, outputs), activation in zip(zip(WIDTHS, WIDTHS[1:]), ("tanh", "linear"))],
                         device=device)


def frames(seed, width):
    random = Random(seed)
    return [[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)] for _ in range(STEPS)]


@unittest.skipIf(DEVICE == "cpu", "the CPU has no matrix path")
class WideLayerTests(unittest.TestCase):
    def setUp(self):
        self.inputs, self.targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])

    def test_a_wide_layer_at_a_small_batch_takes_the_matrix_path(self):
        timed = network(DEVICE)
        with mock.patch.dict(os.environ, {"ELISA_GPU_PROFILE": "1"}):
            timed.train(self.inputs, self.targets, **OPTIONS)
        trained = network(DEVICE)
        trained.train(self.inputs, self.targets, **OPTIONS)
        self.assertEqual(trained.device_metrics["allocated_bytes"], timed.device_metrics["allocated_bytes"])

    def test_a_wide_layer_at_a_small_batch_trains_as_the_cpu_does(self):
        for descent in DESCENTS:
            with self.subTest(descent=descent):
                expected, trained = network("cpu"), network(DEVICE)
                options = dict(OPTIONS, **descent)
                expected_loss = expected.train(self.inputs, self.targets, **options)
                loss = trained.train(self.inputs, self.targets, **options)
                self.assertTrue(isclose(loss, expected_loss, rel_tol=1e-4, abs_tol=1e-7))
                for position, (layer, wanted) in enumerate(zip(trained.layers, expected.layers)):
                    for part in ("weights", "bias", "rates", "errors", "velocity", "second_moment"):
                        for index, (value, target) in enumerate(zip(getattr(layer, part), getattr(wanted, part))):
                            self.assertTrue(isclose(value, target, rel_tol=1e-3, abs_tol=1e-5), (position, part, index))


if __name__ == "__main__":
    unittest.main()
