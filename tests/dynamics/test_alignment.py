"""Phaseless Alignment Learning: backward weights that learn without reading the forward weights."""

from __future__ import annotations

from array import array
from math import isclose, sqrt
import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

import reference_model

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Checkpoint, Floats


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
DT = .1
BATCH, WIDTHS, STEPS = 3, (4, 6, 5, 3), 12
LEARNING: dict[str, Any] = dict(pal_noise=.05, pal_rate=.5, pal_decay=.01, pal_seed=7)
OPTIONS: dict[str, Any] = dict(dt=DT, tau_m=.5, tau_r=.3, eta=.05, eta_backward=.001, **LEARNING)


def matrix(random: Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]


def frames(seed: int, width: int, scale: float = 1., steps: int = STEPS, batch: int = BATCH) -> list[list[list[float]]]:
    random = Random(seed)
    return [matrix(random, batch, width, scale) for _ in range(steps)]


def flat(rows: list[list[float]]) -> list[float]:
    return [value for row in rows for value in row]


def fp32(value: float) -> float:
    return array("f", [value])[0]


def build(seed: int, activations: tuple[Activation, ...] = ("tanh", "logistic", "softmax"), *,
          widths: tuple[int, int, int, int] = WIDTHS) -> tuple[MultilayerGLE, list[dict[str, Any]]]:
    """A backend network whose every layer has backward weights, and reference layers that start alike."""
    random = Random(seed)
    layers, reference = [], []
    for (inputs, outputs), activation in zip(zip(widths, widths[1:]), activations):
        weights, backward = matrix(random, outputs, inputs, .6), matrix(random, inputs, outputs, .6)
        tau_m = [random.uniform(.2, 1.) for _ in range(outputs)]
        tau_r = [random.uniform(.2, 1.) for _ in range(outputs)]
        layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation=activation,
                               tau_m=tau_m, tau_r=tau_r, backward_weights=backward))
        reference.append(reference_model.new_layer(BATCH, weights, activation, tau_m, tau_r, backward))
    return MultilayerGLE(layers, device=DEVICE), reference


def cosine(first: Floats | None, second: list[float]) -> float:
    assert first is not None
    dot = sum(x * y for x, y in zip(first, second))
    return dot / sqrt(sum(x * x for x in first) * sum(y * y for y in second))


def transposed(weights: Floats, inputs: int, outputs: int) -> list[float]:
    """Forward weights of shape (outputs, inputs) laid out as backward weights, (inputs, outputs)."""
    return [weights[neuron * inputs + feature] for feature in range(inputs) for neuron in range(outputs)]


class AlignmentTests(unittest.TestCase):
    def assert_close(self, actual: Floats | None, expected: list[float], label: tuple[int, str]) -> None:
        assert actual is not None
        self.assertEqual(len(actual), len(expected), label)
        for position, (x, y) in enumerate(zip(actual, expected)):
            self.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))

    def compare(self, network: MultilayerGLE, reference: list[dict[str, Any]], supervised: bool,
                inputs: list[list[list[float]]], signals: list[list[list[float]]]) -> None:
        settings: dict[str, Any] = dict(deviation=fp32(OPTIONS["pal_noise"]), rate=OPTIONS["pal_rate"],
                        decay=OPTIONS["pal_decay"], seed=OPTIONS["pal_seed"])
        for step, (frame, signal) in enumerate(zip(inputs, signals)):
            if supervised:
                loss = network.train([frame], [signal], **OPTIONS)
            else:
                network.run([frame], [signal], **OPTIONS)
            expected = reference_model.step_network(reference, frame, signal, supervised, DT, OPTIONS["eta"],
                                                    OPTIONS["eta_backward"], dict(settings, step=step))
            if supervised:
                self.assertTrue(isclose(loss, expected, rel_tol=1e-3, abs_tol=1e-6), (loss, expected))
        for position, (layer, wanted) in enumerate(zip(network.layers, reference)):
            for field in ("weights", "soma", "error_state", "rates", "errors", "feedback"):
                self.assert_close(getattr(layer, field), flat(wanted[field]), (position, field))
            self.assert_close(layer.backward_weights, flat(wanted["backward"]), (position, "backward"))
            self.assert_close(layer.aligned_weights, flat(wanted["aligned"]), (position, "aligned"))

    def test_training_matches_the_reference(self) -> None:
        targets = [[[1. if column == row % WIDTHS[-1] else 0. for column in range(WIDTHS[-1])]
                    for row in range(BATCH)] for _ in range(STEPS)]
        network, reference = build(11)
        first, last = (list(layer.aligned_weights) for layer in (network.layers[0], network.layers[-1]))
        self.compare(network, reference, True, frames(1, WIDTHS[0]), targets)
        # The first layer's inputs are data, which receive no noise, so its aligned weights stay.
        self.assertEqual(list(network.layers[0].aligned_weights), first)
        self.assertNotEqual(list(network.layers[-1].aligned_weights), last)

    def test_alignment_across_complete_and_partial_correlation_bands(self) -> None:
        for outputs in (32, 33, 63, 64, 128, 129):
            with self.subTest(outputs=outputs):
                network, reference = build(17, widths=(4, 6, outputs, 3))
                before = list(network.layers[1].aligned_weights)
                self.compare(network, reference, False, frames(2, 4, steps=3), frames(3, 3, .3, steps=3))
                self.assertNotEqual(network.layers[1].aligned_weights[-1], before[-1])

    def test_error_signals_match_the_reference(self) -> None:
        networks: tuple[tuple[Activation, ...], ...] = (("relu", "tanh", "logistic"), ("linear", "linear", "linear"))
        for activations in networks:
            with self.subTest(activations=activations):
                network, reference = build(12, activations)
                self.compare(network, reference, False, frames(2, WIDTHS[0]), frames(3, WIDTHS[-1], .3))

    def test_the_backward_rule_reads_aligned_weights_in_place_of_forward_weights(self) -> None:
        # A linear layer driven by error signals has errors that do not depend on its forward
        # weights, so only a rule that reads them can tell two such layers' forward weights apart.
        random = Random(41)
        inputs, outputs, batch = 5, 4, 3
        backward = matrix(random, inputs, outputs, 1.)
        chunk, signals = frames(42, inputs, batch=batch), frames(43, outputs, batch=batch)

        def learned(weights: list[list[float]], **learning: Any) -> list[float]:
            network = MultilayerGLE([DenseGLE(batch, inputs, outputs, weights, backward_weights=backward)],
                                    device=DEVICE)
            network.run(chunk, signals, dt=DT, tau_m=.4, tau_r=.3, eta=0., eta_backward=.05, **learning)
            return list(network.layers[0].backward_weights)

        first, second = matrix(random, outputs, inputs, 1.), matrix(random, outputs, inputs, 1.)
        self.assertNotEqual(learned(first), learned(second))
        self.assertEqual(learned(first, pal_noise=.1, pal_rate=1.), learned(second, pal_noise=.1, pal_rate=1.))

    def test_backward_weights_come_to_carry_what_the_forward_weights_imply(self) -> None:
        random = Random(21)
        batch, widths, steps, hold = 8, (5, 6, 4), 2000, 10
        hidden = DenseGLE(batch, widths[0], widths[1], matrix(random, widths[1], widths[0], 1.), activation="tanh")
        output = DenseGLE(batch, widths[1], widths[2], matrix(random, widths[2], widths[1], 1.), activation="tanh",
                          backward_weights=matrix(random, widths[1], widths[2], 1.))
        network = MultilayerGLE([hidden, output], device=DEVICE)
        # Each input pattern and error signal is held for a while, as a presented stimulus would be.
        def held(width: int) -> list[list[list[float]]]:
            return [frame for frame in frames(22 + width, width, steps=steps // hold, batch=batch) for _ in range(hold)]

        def alignments() -> tuple[float, float]:
            layer = network.layers[1]
            implied = transposed(layer.weights, widths[1], widths[2])
            return cosine(layer.backward_weights, implied), cosine(layer.aligned_weights, implied)

        before = alignments()
        network.run(held(widths[0]), held(widths[2]), dt=DT, tau_m=.4, tau_r=.4, eta=0., eta_backward=.02,
                    pal_noise=.1, pal_rate=2.)
        backward, aligned = alignments()
        self.assertLess(abs(before[0]), .5)
        self.assertGreater(aligned, .9)
        self.assertGreater(backward, .9)

    def test_noise_repeats_with_its_seed_and_continues_across_chunks(self) -> None:
        inputs, targets = frames(4, WIDTHS[0]), frames(5, WIDTHS[-1], .5)

        def trained(seed: int, split: int) -> Checkpoint:
            network, _ = build(13)
            network.train(inputs[:split], targets[:split], **dict(OPTIONS, pal_seed=seed))
            resumed = MultilayerGLE.from_state_dict(network.state_dict(), device=DEVICE)
            resumed.train(inputs[split:], targets[split:], **dict(OPTIONS, pal_seed=seed))
            return resumed.state_dict()

        whole = trained(7, 1)
        self.assertEqual(trained(7, STEPS // 2), whole)
        self.assertEqual(whole["steps"], STEPS)
        self.assertNotEqual(trained(8, 1), whole)

    @unittest.skipIf(DEVICE == "cpu", "compares a GPU with the CPU")
    def test_the_device_matches_the_cpu(self) -> None:
        steps = 200
        inputs, targets = frames(10, WIDTHS[0], steps=steps), frames(11, WIDTHS[-1], .5, steps=steps)
        on_device, _ = build(15)
        on_cpu = MultilayerGLE.from_state_dict(on_device.state_dict())
        losses = [network.train(inputs, targets, **OPTIONS) for network in (on_device, on_cpu)]
        self.assertTrue(isclose(*losses, rel_tol=1e-5), losses)
        for position, (actual, expected) in enumerate(zip(on_device.layers, on_cpu.layers)):
            for field in ("weights", "rates", "errors", "backward_weights", "aligned_weights"):
                for x, y in zip(getattr(actual, field), getattr(expected, field)):
                    self.assertTrue(isclose(x, y, rel_tol=1e-4, abs_tol=1e-6), (position, field, x, y))

    def test_populations_train_as_their_networks_would_alone(self) -> None:
        inputs, targets = frames(6, WIDTHS[0]), frames(7, WIDTHS[-1], .5)
        alone = [build(seed)[0] for seed in (31, 32, 33)]
        together = GLEPopulation([MultilayerGLE.from_state_dict(member.state_dict()) for member in alone],
                                 device=DEVICE)
        losses = together.train([inputs] * 3, [targets] * 3, threads=3, **OPTIONS)
        self.assertEqual(losses, tuple(member.train(inputs, targets, **OPTIONS) for member in alone))
        self.assertEqual(together.state_dicts(), [member.state_dict() for member in alone])

    def test_settings_are_validated(self) -> None:
        network, _ = build(14)
        chunk, targets = frames(8, WIDTHS[0], steps=1), frames(9, WIDTHS[-1], steps=1)
        settings: dict[str, Any]
        for settings in (dict(pal_noise=-.1), dict(pal_noise=float("nan")), dict(pal_noise=.1, pal_decay=-1.),
                         dict(pal_seed=-1), dict(pal_seed=2**32)):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                network.train(chunk, targets, **dict(OPTIONS, **settings))
        with self.assertRaises(ValueError):
            DenseGLE(1, 2, 2, [[.1, .2], [.3, .4]], aligned_weights=[[.1, .2], [.3, .4]])


if __name__ == "__main__":
    unittest.main()
