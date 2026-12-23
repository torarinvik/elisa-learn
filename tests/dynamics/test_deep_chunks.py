"""A deep network's chunk must end where the same steps end when each is a chunk of its own.

A backend may run the later layers of one step beside the first layers of
the next. A chunk of one step leaves it nothing to overlap, so the two ways
agree only if the overlap changes nothing.
"""

from __future__ import annotations

import os
from math import isfinite
from random import Random
from typing import Any
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
BATCH, STEPS, NETWORKS = 3, 9, 2
WIDTHS = (2, 5, 4, 6, 3, 5, 4, 6, 3)
PLAIN = ("linear",) * 8
EXTENDED = ("tanh", "logistic", "relu", "linear", "tanh", "relu", "tanh", "softmax")
SMOOTH = ("leaky_relu", "elu", "softplus", "tanh", "leaky_relu", "softplus", "elu", "softmax")
# Layers large enough that a backend stops running segments side by side.
LARGE_WIDTHS, LARGE_BATCH, LARGE_STEPS = (512, 512, 4), 64, 3


def matrix(random: Random, rows: int, columns: int, scale: float = .3) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]


def network(seed: int, activations: tuple[str, ...], extended: bool) -> MultilayerGLE:
    random = Random(seed)
    return MultilayerGLE([
        DenseGLE(BATCH, inputs, outputs, matrix(random, outputs, inputs), activation=activation,
                 tau_m=[random.uniform(.3, 1.) for _ in range(outputs)] if extended else None,
                 backward_weights=matrix(random, inputs, outputs) if extended else None)
        for (inputs, outputs), activation in zip(zip(WIDTHS, WIDTHS[1:]), activations)])


def frames(seed: int, width: int) -> list[list[list[float]]]:
    random = Random(seed)
    return [matrix(random, BATCH, width, 1.) for _ in range(STEPS)]


class DeepChunkTests(unittest.TestCase):
    CASES = (("plain", PLAIN, False, dict(dt=.05, tau_m=.5, tau_r=.3, eta=.005)),
             ("extended", EXTENDED, True, dict(dt=.05, tau_m=.5, tau_r=.3, eta=.005, eta_backward=.001)),
             ("no learning", EXTENDED, True, dict(dt=.05, tau_m=.5, tau_r=.3, eta=0.)),
             ("smooth rectifiers", SMOOTH, True, dict(dt=.05, tau_m=.5, tau_r=.3, eta=.005, eta_backward=.001)))

    def test_one_network(self) -> None:
        inputs, targets = frames(1, WIDTHS[0]), frames(2, WIDTHS[-1])
        options: dict[str, Any]
        for name, activations, extended, options in self.CASES:
            with self.subTest(name):
                whole, stepped = (MultilayerGLE.from_state_dict(network(3, activations, extended).state_dict(),
                                                                device=DEVICE) for _ in range(2))
                whole.train(inputs, targets, **options)
                for frame, target in zip(inputs, targets):
                    stepped.train([frame], [target], **options)
                self.assertTrue(all(map(isfinite, whole.layers[-1].rates)))
                self.assertEqual(stepped.state_dict(), whole.state_dict())

    def test_large_layers(self) -> None:
        random = Random(8)
        layers = [DenseGLE(LARGE_BATCH, inputs, outputs, matrix(random, outputs, inputs, .02))
                  for inputs, outputs in zip(LARGE_WIDTHS, LARGE_WIDTHS[1:])]
        inputs, targets = ([matrix(random, LARGE_BATCH, width, 1.) for _ in range(LARGE_STEPS)]
                           for width in (LARGE_WIDTHS[0], LARGE_WIDTHS[-1]))
        whole, stepped = (MultilayerGLE.from_state_dict(MultilayerGLE(layers).state_dict(), device=DEVICE)
                          for _ in range(2))
        options: dict[str, Any] = dict(dt=.05, tau_m=.5, tau_r=.3, eta=.001)
        loss = whole.train(inputs, targets, **options)
        for frame, target in zip(inputs, targets):
            stepped.train([frame], [target], **options)
        self.assertTrue(isfinite(loss))
        self.assertEqual(stepped.state_dict(), whole.state_dict())

    def test_a_population(self) -> None:
        inputs, targets = frames(4, WIDTHS[0]), frames(5, WIDTHS[-1])
        options: dict[str, Any]
        for name, activations, extended, options in self.CASES:
            with self.subTest(name):
                whole, stepped = (GLEPopulation([network(6 + member, activations, extended)
                                                 for member in range(NETWORKS)], device=DEVICE) for _ in range(2))
                whole.train([inputs] * NETWORKS, [targets] * NETWORKS, **options)
                for frame, target in zip(inputs, targets):
                    stepped.train([[frame]] * NETWORKS, [[target]] * NETWORKS, **options)
                self.assertEqual(stepped.state_dicts(), whole.state_dicts())
