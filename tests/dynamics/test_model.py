"""Activations, per-neuron time constants and learned backward weights."""

from __future__ import annotations

from math import isclose, sqrt, tanh
import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, GLEPopulation, MultilayerGLE

import reference_model

if TYPE_CHECKING:

    from elisa_learn._types import Activation, Floats


DEVICE = os.environ.get("ELISA_TEST_DEVICE", "cpu")
DT = .1
BATCH, WIDTHS, STEPS = 3, (4, 6, 5, 3), 12
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "logistic", "softmax")


def matrix(random: Random, rows: int, columns: int, scale: float) -> list[list[float]]:
    return [[random.uniform(-scale, scale) for _ in range(columns)] for _ in range(rows)]


def build(seed: int, activations: tuple[Activation, ...] = ACTIVATIONS, learned_backward: bool = True,
          own_times: bool = True) -> tuple[MultilayerGLE, list[dict[str, Any]]]:
    """A backend network and the reference layers that start from the same parameters."""
    random = Random(seed)
    layers, reference = [], []
    for (inputs, outputs), activation in zip(zip(WIDTHS, WIDTHS[1:]), activations):
        weights = matrix(random, outputs, inputs, .6)
        backward = matrix(random, inputs, outputs, .6) if learned_backward else None
        tau_m = [random.uniform(.2, 1.) for _ in range(outputs)] if own_times else None
        tau_r = [random.uniform(.2, 1.) for _ in range(outputs)] if own_times else None
        layers.append(DenseGLE(BATCH, inputs, outputs, weights, activation=activation,
                               tau_m=tau_m, tau_r=tau_r, backward_weights=backward))
        reference.append(reference_model.new_layer(BATCH, weights, activation, tau_m or [.5] * outputs,
                                                   tau_r or [.3] * outputs, backward))
    return MultilayerGLE(layers, device=DEVICE), reference


def frames(seed: int, width: int, scale: float = 1.) -> list[list[list[float]]]:
    random = Random(seed)
    return [matrix(random, BATCH, width, scale) for _ in range(STEPS)]


def assert_close(case: ModelTests, actual: Floats | None, expected: list[float], label: object) -> None:
    assert actual is not None
    for position, (x, y) in enumerate(zip(actual, expected)):
        case.assertTrue(isclose(x, y, rel_tol=2e-3, abs_tol=2e-5), (label, position, x, y))


def flat(rows: list[list[float]]) -> list[float]:
    return [value for row in rows for value in row]


class ModelTests(unittest.TestCase):
    # Small enough that the second differences behind the backward rule stay tame.
    OPTIONS: dict[str, Any] = dict(dt=DT, tau_m=.5, tau_r=.3, eta=.05, eta_backward=.001)

    def compare(self, network: MultilayerGLE, reference: list[dict[str, Any]], supervised: bool,
                inputs: list[list[list[float]]], signals: list[list[list[float]]]) -> None:
        for frame, signal in zip(inputs, signals):
            if supervised:
                loss = network.train([frame], [signal], **self.OPTIONS)
            else:
                network.run([frame], [signal], **self.OPTIONS)
            expected = reference_model.step_network(reference, frame, signal, supervised, DT,
                                                    self.OPTIONS["eta"], self.OPTIONS["eta_backward"])
            if supervised:
                self.assertTrue(isclose(loss, expected, rel_tol=1e-3, abs_tol=1e-6), (loss, expected))
        for position, (layer, wanted) in enumerate(zip(network.layers, reference)):
            for field in ("weights", "soma", "error_state", "rates", "errors", "feedback"):
                assert_close(self, getattr(layer, field), flat(wanted[field]), (position, field))
            assert_close(self, layer.bias, wanted["bias"], (position, "bias"))
            if wanted["backward"] is not None:
                assert_close(self, layer.backward_weights, flat(wanted["backward"]), (position, "backward"))

    def test_training_on_targets_matches_the_reference(self) -> None:
        targets = [[[1. if column == row % WIDTHS[-1] else 0. for column in range(WIDTHS[-1])]
                    for row in range(BATCH)] for _ in range(STEPS)]
        for learned_backward, own_times in ((True, True), (False, True), (True, False), (False, False)):
            with self.subTest(learned_backward=learned_backward, own_times=own_times):
                network, reference = build(11, learned_backward=learned_backward, own_times=own_times)
                self.compare(network, reference, True, frames(1, WIDTHS[0]), targets)

    def test_error_signals_match_the_reference(self) -> None:
        networks: tuple[tuple[Activation, ...], ...] = (
            ("relu", "tanh", "logistic"), ("linear", "linear", "linear"), ("tanh", "relu", "softmax"),
            ("leaky_relu", "elu", "softplus"), ("softplus", "leaky_relu", "softmax"))
        for activations in networks:
            with self.subTest(activations=activations):
                network, reference = build(12, activations=activations)
                self.compare(network, reference, False, frames(2, WIDTHS[0]), frames(3, WIDTHS[-1], .3))

    def test_weight_decay_matches_the_reference(self) -> None:
        decay = .5
        cases: tuple[tuple[tuple[Activation, ...], bool], ...] = (
            (ACTIVATIONS, True), (("linear", "linear", "linear"), False))
        for activations, learned_backward in cases:
            with self.subTest(activations=activations):
                network, reference = build(14, activations=activations, learned_backward=learned_backward,
                                           own_times=learned_backward)
                for frame, target in zip(frames(8, WIDTHS[0]), frames(9, WIDTHS[-1], .5)):
                    network.train([frame], [target], weight_decay=decay, **self.OPTIONS)
                    reference_model.step_network(reference, frame, target, True, DT, self.OPTIONS["eta"],
                                                 self.OPTIONS["eta_backward"], weight_decay=decay)
                for position, (layer, wanted) in enumerate(zip(network.layers, reference)):
                    assert_close(self, layer.weights, flat(wanted["weights"]), (position, "weights"))
                    assert_close(self, layer.bias, wanted["bias"], (position, "bias"))

    def test_weight_decay_shrinks_weights_without_a_gradient(self) -> None:
        network, _ = build(15, activations=("linear", "linear", "linear"), learned_backward=False, own_times=False)
        before = [list(layer.weights) for layer in network.layers]
        silence = [[[0.] * WIDTHS[-1] for _ in range(BATCH)]]
        network.run([[[0.] * WIDTHS[0] for _ in range(BATCH)]], silence, dt=DT, tau_m=.5, tau_r=.3, eta=.1,
                    weight_decay=2.)
        for layer, old in zip(network.layers, before):
            assert_close(self, layer.weights, [value * (1 - .1 * 2.) for value in old], "decayed")
        with self.assertRaises(ValueError):
            network.run([], [], dt=DT, tau_m=.5, tau_r=.3, eta=.1, weight_decay=-1.)
        with self.assertRaises(ValueError):
            network.run([], [], dt=DT, tau_m=.5, tau_r=.3, eta=1., weight_decay=1.)

    def test_chunks_match_single_steps_and_checkpoints_resume(self) -> None:
        inputs, targets = frames(4, WIDTHS[0]), frames(5, WIDTHS[-1], .5)
        whole, _ = build(13)
        stepped, _ = build(13)
        whole.train(inputs, targets, **self.OPTIONS)
        half = STEPS // 2
        stepped.train(inputs[:half], targets[:half], **self.OPTIONS)
        resumed = MultilayerGLE.from_state_dict(stepped.state_dict(), device=DEVICE)
        resumed.train(inputs[half:], targets[half:], **self.OPTIONS)
        self.assertEqual(resumed.state_dict(), whole.state_dict())
        self.assertEqual(resumed.layers[0].activation, "tanh")

    def test_backward_weights_come_to_carry_what_the_forward_weights_imply(self) -> None:
        random = Random(21)
        inputs, outputs, batch, steps = 5, 7, 8, 400
        weights, backward = matrix(random, outputs, inputs, 1.), matrix(random, inputs, outputs, 1.)
        network = MultilayerGLE([DenseGLE(batch, inputs, outputs, weights, backward_weights=backward)],
                                device=DEVICE)

        def alignment() -> float:
            layer = network.layers[0]
            carried = flat([[layer.weights[neuron * inputs + feature] for neuron in range(outputs)]
                            for feature in range(inputs)])
            dot = sum(x * y for x, y in zip(carried, layer.backward_weights))
            return dot / sqrt(sum(x * x for x in carried) * sum(y * y for y in layer.backward_weights))

        before = alignment()
        for _ in range(steps):
            network.run([matrix(random, batch, inputs, 1.)], [matrix(random, batch, outputs, 1.)],
                        dt=DT, tau_m=.4, tau_r=.4, eta=0., eta_backward=.02)
        self.assertLess(abs(before), .5)
        self.assertGreater(alignment(), .98)

    def test_equal_time_constants_follow_the_input_at_once(self) -> None:
        # With tau_r equal to tau_m a layer is a Latent Equilibrium layer: its rates carry no lag.
        random = Random(5)
        first, second = matrix(random, 4, 3, .6), matrix(random, 2, 4, .6)
        network = MultilayerGLE([DenseGLE(1, 3, 4, first, activation="tanh"),
                                 DenseGLE(1, 4, 2, second, activation="tanh")], device=DEVICE)
        inputs = [[[random.uniform(-1, 1) for _ in range(3)]] for _ in range(5)]
        _, rates = network.train(inputs, [[[0., 0.]]] * 5, record_layer=-1, dt=DT, tau_m=.4, tau_r=.4, eta=0.)

        def layer(weights: list[list[float]], values: list[float]) -> list[float]:
            return [tanh(sum(weight * value for weight, value in zip(row, values))) for row in weights]

        for frame, recorded in zip(inputs, rates.tolist()):
            for rate, expected in zip(recorded[0], layer(second, layer(first, frame[0]))):
                self.assertTrue(isclose(rate, expected, rel_tol=1e-5, abs_tol=1e-6), (rate, expected))

    def test_cpu_workers_record_the_same_hidden_states_as_one_thread(self) -> None:
        # The narrow network sweeps all layers together. The wide one shares
        # one layer at a time, with the output layer left to a single worker.
        batch = 16
        for width in (32, 144):
            with self.subTest(width=width):
                random = Random(17)
                inputs = [matrix(random, batch, width, .2) for _ in range(4)]
                targets = [matrix(random, batch, 3, .1) for _ in inputs]
                alone = MultilayerGLE.from_widths(batch, (width, width, 3), seed=42, activation="tanh",
                                                  device="cpu")
                together = MultilayerGLE.from_state_dict(alone.state_dict(), device="cpu")
                options: dict[str, Any] = dict(dt=DT, tau_m=.5, tau_r=.3, eta=.01, record_layer=0)
                loss, rates = alone.train(inputs, targets, threads=1, **options)
                shared_loss, shared_rates = together.train(inputs, targets, threads=2, **options)
                self.assertEqual(loss, shared_loss)
                self.assertEqual(rates.tolist(), shared_rates.tolist())
                self.assertEqual(alone.state_dict(), together.state_dict())

    def test_populations_and_threads_train_the_same_networks(self) -> None:
        inputs, targets = frames(6, WIDTHS[0]), frames(7, WIDTHS[-1], .5)
        alone = [build(seed)[0] for seed in (31, 32, 33)]
        together = GLEPopulation([MultilayerGLE.from_state_dict(member.state_dict()) for member in alone],
                                 device=DEVICE)
        losses = together.train([inputs] * 3, [targets] * 3, threads=3, **self.OPTIONS)
        self.assertEqual(losses, tuple(member.train(inputs, targets, **self.OPTIONS) for member in alone))
        self.assertEqual(together.state_dicts(), [member.state_dict() for member in alone])

    def test_a_reset_starts_the_same_trajectory_again(self) -> None:
        inputs, targets = frames(8, WIDTHS[0]), frames(9, WIDTHS[-1], .5)
        frozen: dict[str, Any] = dict(self.OPTIONS, eta=0., eta_backward=0.)
        network, _ = build(14)
        first = network.train(inputs, targets, **frozen)
        network.reset_state()
        self.assertEqual(network.train(inputs, targets, **frozen), first)
        population = GLEPopulation([build(seed)[0] if DEVICE == "cpu" else
                                    MultilayerGLE.from_state_dict(build(seed)[0].state_dict())
                                    for seed in (15, 16)], device=DEVICE)
        together = population.train([inputs] * 2, [targets] * 2, **frozen)
        population.reset_state()
        self.assertEqual(population.train([inputs] * 2, [targets] * 2, **frozen), together)

    def test_unsupported_models_are_refused(self) -> None:
        weights = [[.1, .2], [.3, .4]]
        with self.assertRaises(ValueError):
            DenseGLE(1, 2, 2, weights, activation="swish")
        with self.assertRaises(ValueError):
            DenseGLE(1, 2, 2, weights, tau_m=[1., 0.])
        with self.assertRaises(ValueError):
            MultilayerGLE([DenseGLE(1, 2, 2, weights, activation="softmax"), DenseGLE(1, 2, 2, weights)])
        with self.assertRaises(ValueError):
            MultilayerGLE([DenseGLE(1, 2, 2, weights, tau_r=[.01, 1.])]).run(
                [[[0., 0.]]], [[[0., 0.]]], dt=DT, tau_m=1., tau_r=1., eta=0.)


if __name__ == "__main__":
    unittest.main()
