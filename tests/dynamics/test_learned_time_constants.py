"""Time constants that learn: against the reference model, from a checkpoint, and on a time scale to find."""

from __future__ import annotations

from math import isclose, isfinite
import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

import reference_model

if TYPE_CHECKING:
    from array import array

    from elisa_learn._types import Activation


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
DT = .1
BATCH, WIDTHS, STEPS = 3, (4, 6, 5, 3), 12
OPTIONS: dict[str, Any] = dict(dt=DT, tau_m=.5, tau_r=.3, eta=.05, eta_tau=.02)


def build(seed: int, activations: tuple[Activation, ...] = ("tanh", "logistic", "softmax"),
          learns: tuple[bool, bool, bool] = (True, True, True)) -> tuple[MultilayerGLE, list[dict[str, Any]]]:
    """A backend network whose layers keep their own time constants, and the reference layers that match it."""
    random = Random(seed)
    layers, reference = [], []
    for (inputs, outputs), activation, learning in zip(zip(WIDTHS, WIDTHS[1:]), activations, learns):
        weights = [[random.uniform(-.6, .6) for _ in range(inputs)] for _ in range(outputs)]
        tau_m = [random.uniform(.3, 1.) for _ in range(outputs)]
        tau_r = [random.uniform(.15, .4) for _ in range(outputs)]
        layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation=activation, tau_m=tau_m, tau_r=tau_r,
                               learns_time_constants=learning))
        reference.append(reference_model.new_layer(BATCH, weights, activation, tau_m, tau_r, None,
                                                   learns_time=learning))
    return MultilayerGLE(layers, device=DEVICE), reference


def frames(seed: int, width: int, steps: int = STEPS) -> list[list[list[float]]]:
    random = Random(seed)
    return [[[random.uniform(-1., 1.) for _ in range(width)] for _ in range(BATCH)] for _ in range(steps)]


class LearnedTimeConstantTests(unittest.TestCase):
    def assert_close(self, actual: array[float], expected: list[float], label: tuple[int, str]) -> None:
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))

    def compare(self, network: MultilayerGLE, reference: list[dict[str, Any]], supervised: bool,
                inputs: list[list[list[float]]], signals: list[list[list[float]]]) -> None:
        for frame, signal in zip(inputs, signals):
            if supervised:
                network.train([frame], [signal], **OPTIONS)
            else:
                network.run([frame], [signal], **OPTIONS)
            reference_model.step_network(reference, frame, signal, supervised, DT, OPTIONS["eta"], 0.,
                                         eta_tau=OPTIONS["eta_tau"])
        for position, (layer, wanted) in enumerate(zip(network.layers, reference)):
            for field in ("tau_m", "tau_r", "bias"):
                self.assert_close(getattr(layer, field), wanted[field], (position, field))
            for field in ("weights", "rates", "errors"):
                self.assert_close(getattr(layer, field), [value for row in wanted[field] for value in row],
                                  (position, field))

    def test_training_on_targets_matches_the_reference(self) -> None:
        targets = [[[1. if column == row % WIDTHS[-1] else 0. for column in range(WIDTHS[-1])]
                    for row in range(BATCH)] for _ in range(STEPS)]
        for learns in ((True, True, True), (False, True, False)):
            with self.subTest(learns=learns):
                network, reference = build(5, learns=learns)
                before = [list(layer.tau_m) for layer in network.layers]
                self.compare(network, reference, True, frames(1, WIDTHS[0]), targets)
                for layer, earlier, learning in zip(network.layers, before, learns):
                    self.assertEqual(list(layer.tau_m) != earlier, learning)

    def test_running_on_error_signals_matches_the_reference(self) -> None:
        network, reference = build(6, activations=("tanh", "elu", "linear"))
        self.compare(network, reference, False, frames(2, WIDTHS[0]), frames(3, WIDTHS[-1]))

    def test_a_zero_rate_leaves_the_time_constants_and_the_activity_as_they_are(self) -> None:
        learning, _ = build(7)
        fixed, _ = build(7, learns=(False, False, False))
        targets, still = frames(4, WIDTHS[-1]), dict(OPTIONS, eta_tau=0.)
        for network in (learning, fixed):
            network.train(frames(1, WIDTHS[0]), targets, **still)
        for trained, kept in zip(learning.layers, fixed.layers):
            self.assertEqual(list(trained.tau_m), list(kept.tau_m))
            self.assertEqual(list(trained.rates), list(kept.rates))

    def test_a_restored_checkpoint_continues_exactly(self) -> None:
        network, _ = build(8)
        inputs, targets = frames(1, WIDTHS[0], 2 * STEPS), frames(4, WIDTHS[-1], 2 * STEPS)
        network.train(inputs[:STEPS], targets[:STEPS], **OPTIONS)
        restored = MultilayerGLE.from_state_dict(network.state_dict(), device=DEVICE)
        for each in (network, restored):
            each.train(inputs[STEPS:], targets[STEPS:], **OPTIONS)
        for original, copy in zip(network.layers, restored.layers):
            self.assertTrue(copy.learns_time_constants)
            for field in ("tau_m", "tau_r", "time_state", "time_moments", "rates"):
                self.assertEqual(list(getattr(original, field)), list(getattr(copy, field)), field)

    def test_a_neuron_finds_the_time_scale_of_its_target(self) -> None:
        """One linear neuron with a fixed weight learns to low-pass its input as its target does, over two."""
        random, batch, steps, scale = Random(9), 8, 4000, 2.
        inputs = [[[random.gauss(0., 1.)] for _ in range(batch)] for _ in range(steps)]
        potentials, targets = [0.] * batch, []
        for frame in inputs:
            potentials = [potential + DT * (row[0] - potential) / scale for potential, row in zip(potentials, frame)]
            targets.append([[potential] for potential in potentials])
        network = MultilayerGLE([DenseGLE(batch, 1, 1, [[1.]], tau_m=[.5], tau_r=[.5], learns_time_constants=True)],
                                device=DEVICE)
        network.train(inputs, targets, dt=DT, tau_m=1., tau_r=1., eta=0., eta_tau=.01)
        layer = network.layers[0]
        self.assertTrue(isclose(layer.tau_m[0], scale, rel_tol=.1), list(layer.tau_m))
        self.assertLess(layer.tau_r[0], 2 * DT, list(layer.tau_r))

    def test_time_constants_stay_between_the_step_and_where_a_neuron_stands_still(self) -> None:
        """A neuron held at zero against a steady drive gains from ever slower membranes and ever less look-ahead."""
        network = MultilayerGLE([DenseGLE(1, 1, 1, [[1.]], tau_m=[.5], tau_r=[.5], learns_time_constants=True)],
                                device=DEVICE)
        network.train([[[1.]]] * 200, [[[0.]]] * 200, dt=DT, tau_m=1., tau_r=1., eta=0., eta_tau=1.)
        layer = network.layers[0]
        self.assertTrue(isclose(layer.tau_m[0], DT * 2 ** 23, rel_tol=1e-6), list(layer.tau_m))
        self.assertTrue(isclose(layer.tau_r[0], DT, rel_tol=1e-6), list(layer.tau_r))
        self.assertTrue(isfinite(layer.rates[0]), list(layer.rates))

    def test_learning_asks_for_own_time_constants_and_a_rate_of_at_least_zero(self) -> None:
        with self.assertRaises(ValueError):
            DenseGLE(1, 1, 1, [[1.]], learns_time_constants=True)
        network, _ = build(10)
        with self.assertRaises(ValueError):
            network.train(frames(1, WIDTHS[0], 1), frames(4, WIDTHS[-1], 1), **dict(OPTIONS, eta_tau=-.1))


if __name__ == "__main__":
    unittest.main()
