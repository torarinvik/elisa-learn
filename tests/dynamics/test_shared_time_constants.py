"""Neurons that share the network's time constants step as if each had been given the same ones."""

from __future__ import annotations

import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from elisa_learn._types import Activation


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
# A linear layer that shares the network's time constants is a plain layer, which steps on a path of its own.
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic", "relu", "leaky_relu", "elu", "softplus")
WIDTHS = (6, 9, 7, 4)
BATCH, STEPS = 5, 3
OPTIONS: dict[str, Any] = dict(dt=.2, tau_m=.7, tau_r=.4, eta=.05)


def network(activation: Activation, last_activation: Activation, each_neuron: bool) -> MultilayerGLE:
    """Hidden layers of `activation`; with `each_neuron`, every neuron is given the network's time constants."""
    random = Random(11)

    def layer(inputs: int, outputs: int, kind: str) -> DenseGLE:
        constants = dict(tau_m=[OPTIONS["tau_m"]] * outputs, tau_r=[OPTIONS["tau_r"]] * outputs) if each_neuron else {}
        return DenseGLE(BATCH, inputs, outputs, [random.uniform(-.5, .5) for _ in range(inputs * outputs)],
                        activation=kind, **constants)

    kinds = [activation] * (len(WIDTHS) - 2) + [last_activation]
    return MultilayerGLE([layer(inputs, outputs, kind) for inputs, outputs, kind in zip(WIDTHS, WIDTHS[1:], kinds)],
                         device=DEVICE)


def chunk(random: Random, width: int) -> list[list[list[float]]]:
    return [[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)] for _ in range(STEPS)]


class SharedTimeConstantTests(unittest.TestCase):
    def assert_same_steps(self, activation: Activation, last_activation: Activation) -> None:
        random = Random(3)
        inputs, targets = chunk(random, WIDTHS[0]), chunk(random, WIDTHS[-1])
        shared = network(activation, last_activation, each_neuron=False)
        each = network(activation, last_activation, each_neuron=True)
        for _ in range(2):
            self.assertEqual(shared.train(inputs, targets, **OPTIONS), each.train(inputs, targets, **OPTIONS))
        for shared_layer, each_layer in zip(shared.state_dict()["layers"], each.state_dict()["layers"]):
            for field in ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback"):
                self.assertEqual(shared_layer[field], each_layer[field], field)

    def test_every_activation_steps_alike_with_shared_or_own_time_constants(self) -> None:
        for activation in ACTIVATIONS:
            with self.subTest(activation=activation):
                self.assert_same_steps(activation, activation)

    def test_a_softmax_layer_steps_alike_with_shared_or_own_time_constants(self) -> None:
        self.assert_same_steps("tanh", "softmax")


if __name__ == "__main__":
    unittest.main()
