"""Momentum: every forward weight and bias moves along a velocity that carries its earlier gradients."""

from __future__ import annotations

from math import isclose
import os
from pathlib import Path
from random import Random
from typing import TYPE_CHECKING, Any
import tempfile
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

import reference_model

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Device


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
DT = .1
BATCH, WIDTHS, STEPS = 3, (4, 6, 5, 3), 12
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic", "softmax")
OPTIONS: dict[str, Any] = dict(dt=DT, tau_m=.5, tau_r=.3, eta=.05)
MOMENTUM = .9


def matrix(random: Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]


def flat(rows: list[list[float]]) -> list[float]:
    return [value for row in rows for value in row]


def build(seed: int, device: Device = DEVICE, backward: bool = True) -> tuple[MultilayerGLE, list[dict[str, Any]]]:
    """A network of tanh, logistic and softmax layers, and the reference layers that start alike."""
    random = Random(seed)
    layers, reference = [], []
    for (inputs, outputs), activation in zip(zip(WIDTHS, WIDTHS[1:]), ACTIVATIONS):
        weights = matrix(random, outputs, inputs, .6)
        backward_weights = matrix(random, inputs, outputs, .6) if backward else None
        layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation=activation,
                               backward_weights=backward_weights))
        reference.append(reference_model.new_layer(BATCH, weights, activation, [.5] * outputs, [.3] * outputs,
                                                   backward_weights))
    return MultilayerGLE(layers, device=device), reference


def frames(seed: int, width: int, scale: float = 1.) -> list[list[list[float]]]:
    random = Random(seed)
    return [matrix(random, BATCH, width, scale) for _ in range(STEPS)]


def with_velocities(network: MultilayerGLE, seed: int) -> MultilayerGLE:
    """A copy of `network` whose layers already keep velocities, drawn at random."""
    random = Random(seed)
    checkpoint = network.state_dict()
    for layer in checkpoint["layers"]:
        layer["velocity"] = [random.uniform(-1., 1.) for _ in range(len(layer["weights"]) + len(layer["bias"]))]
    return MultilayerGLE.from_state_dict(checkpoint, device=network.device)


class MomentumTests(unittest.TestCase):
    def assert_close(self, actual: list[float], expected: list[float], label: tuple[tuple[bool, int], str]) -> None:
        self.assertEqual(len(actual), len(expected), label)
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))

    def test_momentum_matches_the_reference(self) -> None:
        # Nesterov's rule looks one step ahead along the same velocities.
        for nesterov in (False, True):
            network, reference = build(31)
            for frame, target in zip(frames(32, WIDTHS[0]), frames(33, WIDTHS[-1], .5)):
                network.train([frame], [target], momentum=MOMENTUM, nesterov=nesterov, eta_backward=.001, **OPTIONS)
                reference_model.step_network(reference, frame, target, True, DT, OPTIONS["eta"], .001,
                                             momentum=MOMENTUM, nesterov=nesterov)
            for position, (layer, wanted) in enumerate(zip(network.state_dict()["layers"], reference)):
                label = (nesterov, position)
                self.assert_close(layer["weights"], flat(wanted["weights"]), (label, "weights"))
                self.assert_close(layer["bias"], wanted["bias"], (label, "bias"))
                self.assert_close(layer["velocity"], flat(wanted["velocity"]) + wanted["bias_velocity"],
                                  (label, "velocity"))

    def test_without_momentum_velocities_change_no_bits(self) -> None:
        plain, _ = build(34)
        carrying = with_velocities(plain, 35)
        inputs, targets = frames(36, WIDTHS[0]), frames(37, WIDTHS[-1], .5)
        for network in (plain, carrying):
            network.train(inputs, targets, weight_decay=.1, **OPTIONS)
        for kept, carried in zip(plain.state_dict()["layers"], carrying.state_dict()["layers"]):
            for field in ("weights", "bias", "soma", "error_state", "rates", "errors", "feedback"):
                self.assertEqual(kept[field], carried[field], field)

    def test_the_first_step_from_rest_is_a_plain_step(self) -> None:
        plain, _ = build(38)
        moving, _ = build(38)
        inputs, targets = frames(39, WIDTHS[0])[:1], frames(40, WIDTHS[-1], .5)[:1]
        self.assertEqual(plain.train(inputs, targets, **OPTIONS),
                         moving.train(inputs, targets, momentum=MOMENTUM, **OPTIONS))
        for kept, carried in zip(plain.state_dict()["layers"], moving.state_dict()["layers"]):
            self.assertEqual((kept["weights"], kept["bias"]), (carried["weights"], carried["bias"]))
            self.assertNotIn("velocity", kept)

    def test_velocities_resume_from_checkpoints_copies_and_files(self) -> None:
        inputs, targets = frames(41, WIDTHS[0]), frames(42, WIDTHS[-1], .5)
        half = STEPS // 2
        whole, _ = build(43)
        whole.train(inputs, targets, momentum=MOMENTUM, **OPTIONS)
        stepped, _ = build(43)
        stepped.train(inputs[:half], targets[:half], momentum=MOMENTUM, **OPTIONS)
        with tempfile.TemporaryDirectory() as folder:
            stepped.save(Path(folder) / "network.json")
            loaded = MultilayerGLE.load(Path(folder) / "network.json", device=DEVICE)
        resumed = [MultilayerGLE.from_state_dict(stepped.state_dict(), device=DEVICE), stepped.copy(),
                   stepped.with_batch(BATCH), loaded]
        for position, network in enumerate(resumed):
            if position == 2:
                # A network with a new batch starts from rest, so it can only match one that does too.
                continue
            network.train(inputs[half:], targets[half:], momentum=MOMENTUM, **OPTIONS)
            self.assertEqual(network.state_dict(), whole.state_dict(), position)
        self.assertEqual([layer["velocity"] for layer in resumed[2].state_dict()["layers"]],
                         [layer["velocity"] for layer in stepped.state_dict()["layers"]])

    def test_a_frozen_layer_keeps_its_weights_and_velocities(self) -> None:
        network, _ = build(44)
        inputs, targets = frames(45, WIDTHS[0]), frames(46, WIDTHS[-1], .5)
        network.train(inputs[:2], targets[:2], momentum=MOMENTUM, **OPTIONS)
        network.set_eta_scale(0, 0.)
        before = network.state_dict()["layers"][0]
        network.train(inputs[2:], targets[2:], momentum=MOMENTUM, **OPTIONS)
        after = network.state_dict()["layers"][0]
        self.assertEqual((after["weights"], after["bias"], after["velocity"]),
                         (before["weights"], before["bias"], before["velocity"]))

    def test_population_networks_with_momentum_train_as_they_would_alone(self) -> None:
        for nesterov in (False, True):
            with self.subTest(nesterov=nesterov):
                learning: dict[str, Any] = dict(OPTIONS, momentum=MOMENTUM, nesterov=nesterov)
                alone = [build(47 + network, device="cpu", backward=False)[0] for network in range(3)]
                population = GLEPopulation([network.copy() for network in alone], device=DEVICE)
                inputs = [frames(50 + network, WIDTHS[0]) for network in range(3)]
                targets = [frames(53 + network, WIDTHS[-1], .5) for network in range(3)]
                for half in (slice(0, STEPS // 2), slice(STEPS // 2, STEPS)):
                    losses = population.train([chunk[half] for chunk in inputs], [chunk[half] for chunk in targets],
                                              **learning)
                moved = [network.copy(device=DEVICE) for network in alone]
                for network, chunk, wanted in zip(moved, inputs, targets):
                    for half in (slice(0, STEPS // 2), slice(STEPS // 2, STEPS)):
                        loss = network.train(chunk[half], wanted[half], **learning)
                self.assertEqual(losses[-1], loss)
                self.assertEqual(population.state_dicts(), [network.state_dict() for network in moved])

    def test_momentum_gives_the_same_bits_on_any_number_of_threads(self) -> None:
        # A network of small layers is swept by the threads together; a wide one is shared layer by layer.
        for batch, widths in ((40, (3, 24, 20, 5)), (64, (70, 160, 48, 10))):
            with self.subTest(widths=widths):
                random = Random(sum(widths))
                inputs = [matrix(random, batch, widths[0], 1.) for _ in range(4)]
                targets = [matrix(random, batch, widths[-1], .5) for _ in range(4)]
                states = []
                for threads in (1, 3, 10):
                    network = MultilayerGLE.from_widths(batch, widths, seed=60, device=DEVICE)
                    network.train(inputs, targets, momentum=MOMENTUM, threads=threads, **OPTIONS)
                    network.train(inputs, targets, momentum=MOMENTUM, threads=threads, **OPTIONS)
                    states.append(network.state_dict())
                self.assertEqual(states[1], states[0])
                self.assertEqual(states[2], states[0])

    def test_momentum_speeds_up_a_slow_descent(self) -> None:
        random = Random(56)
        weights = matrix(random, 1, 8, .1)
        teacher = [random.uniform(-1., 1.) for _ in range(8)]
        samples = [[random.uniform(-1., 1.) for _ in range(8)] for _ in range(BATCH * 200)]
        inputs = [samples[step * BATCH:(step + 1) * BATCH] for step in range(200)]
        targets = [[[sum(w * x for w, x in zip(teacher, row))] for row in frame] for frame in inputs]
        losses = []
        for momentum in (0., MOMENTUM):
            network = MultilayerGLE([DenseGLE(BATCH, 8, 1, weights)], device=DEVICE)
            network.train(inputs[:150], targets[:150], dt=1., tau_m=1., tau_r=1., eta=.01, momentum=momentum)
            losses.append(network.evaluate(inputs[150:], targets[150:], dt=1., tau_m=1., tau_r=1.))
        self.assertLess(losses[1], losses[0] / 4)

    def test_momentum_outside_zero_to_one_is_refused(self) -> None:
        network, _ = build(57)
        inputs, targets = frames(58, WIDTHS[0])[:1], frames(59, WIDTHS[-1])[:1]
        for momentum in (-.1, 1., float("nan")):
            with self.subTest(momentum=momentum), self.assertRaises(ValueError):
                network.train(inputs, targets, momentum=momentum, **OPTIONS)

    def test_nesterov_needs_a_momentum_and_plain_descent(self) -> None:
        network, _ = build(62)
        inputs, targets = frames(63, WIDTHS[0])[:1], frames(64, WIDTHS[-1])[:1]
        settings: dict[str, Any]
        for settings in (dict(nesterov=True), dict(nesterov=True, optimizer="adam")):
            with self.subTest(**settings), self.assertRaises(ValueError):
                network.train(inputs, targets, **settings, **OPTIONS)
        with self.assertRaises(TypeError):
            network.train(inputs, targets, momentum=MOMENTUM, nesterov="yes", **OPTIONS)


if __name__ == "__main__":
    unittest.main()
