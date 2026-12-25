"""Gates on what layers read, and on how far their weights may move."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import (ActorCritic, GLEPopulation, MultilayerGLE, RowTrainer, SignalTrainer,
                                      SuccessorPredictor)
from credit.test_signal_trainer import (BATCH, INPUTS, SIGNALS, STEPS, TIMING, WIDTHS, frames, network, noise,
                                        parameters)

if TYPE_CHECKING:
    from collections.abc import Callable

    from elisa_learn._types import Dynamics, Floats

SLOW: Dynamics = {"dt": 0.1, "tau_m": 0.5, "tau_r": 0.5}


def ways() -> tuple[dict[str, Any], ...]:
    """Every way of descending: the trainer's arguments."""
    return (dict(), dict(momentum=0.9), dict(momentum=0.9, nesterov=True), dict(optimizer="adam"),
            dict(weight_decay=0.1), dict(optimizer="adam", weight_decay=0.1))


def shares(model: MultilayerGLE, seed: int = 9) -> list[array[float]]:
    """For every layer, a random mix of weights that may not move, may move halfway, and may move freely."""
    generator = Random(seed)
    return [array("f", (generator.choice((0.0, 0.5, 1.0)) for _ in range((layer.inputs + 1) * layer.outputs)))
            for layer in model.layers]


class PlasticityTests(unittest.TestCase):
    def check(self, build: Callable[..., Any], train: Callable[..., Any],
              network: Callable[..., Any] = lambda built: built) -> None:
        """One update with gates goes each weight's share of the way that it goes without."""
        before, free, gated = build(), build(), build()
        mixed = shares(network(gated))
        for position, values in enumerate(mixed):
            network(gated).set_plasticity(position, values)
        train(free)
        train(gated)
        before, free, gated = map(network, (before, free, gated))
        moved = 0
        for layer, values in enumerate(mixed):
            parts = [list(model.layers[layer].weights) + list(model.layers[layer].bias)
                     for model in (before, free, gated)]
            for start, whole, own, share in zip(*parts, values):
                self.assertAlmostEqual(own, start + share * (whole - start), places=5)
                moved += abs(whole - start) > 1e-5
                if not share:
                    self.assertEqual(own, start)
        self.assertGreater(moved, 10)

    def test_every_way_of_training(self) -> None:
        for widths in ((4, 5, 2), (40, 37, 70, 3)):
            inputs, targets = (frames(noise(4 * width, seed), width, batch=4) for seed, width in
                               ((1, widths[0]), (2, widths[-1])))
            way: dict[str, Any]
            for way in ways():
                with self.subTest(widths=widths, **way):
                    def build() -> MultilayerGLE:
                        return MultilayerGLE.from_widths(4, widths, seed=1)

                    self.check(build, lambda model: model.train(inputs, targets, eta=0.1, **SLOW, **way))

                    def by_signals(model: MultilayerGLE) -> None:
                        trainer = SignalTrainer(model, **SLOW, **way)
                        trainer.forward(inputs)
                        trainer.learn(0.1, targets)

                    self.check(build, by_signals)

    def test_prediction(self) -> None:
        observations, targets = frames(noise(6 * 2 * 4), 4, batch=2), frames(noise(6 * 2 * 4, 2), 4, batch=2)
        actions = [[1, 0], [0, 1], [1, 1], [0, 0], [1, 0], [0, 1]]
        for credit in ("forward", "reverse"):
            for optimizer in ("sgd", "adam"):
                with self.subTest(credit=credit, optimizer=optimizer):
                    self.check(lambda: SuccessorPredictor(2, 4, (6,), 2, 4, seed=1, **SLOW),
                               lambda predictor: predictor.train_blocks(
                                   observations, actions, targets, block=6, eta=0.1, start=True,
                                   optimizer=optimizer, temporal_credit=credit),
                               lambda predictor: predictor.network)

    def test_networks_trained_together(self) -> None:
        inputs, targets = (memoryview(noise(2 * 3 * 2 * width, seed)).cast("B").cast("f", (2, 3, 2, width))
                           for seed, width in ((1, 4), (2, 2)))

        def train(model: MultilayerGLE) -> None:
            population = GLEPopulation([model.copy(), model.copy()])
            population.train(inputs, targets, eta=0.1, **SLOW)
            trained = population.network(0)
            model.load_state_dict(trained.state_dict())

        def build() -> MultilayerGLE:
            return MultilayerGLE.from_widths(2, [4, 5, 2], seed=1)

        # Three updates compound, so only the weights that may not move are known to the last bit.
        gated = build()
        values = array("f", [0.0, 1.0] * 12 + [0.0])
        gated.set_plasticity(0, values)
        before = list(gated.layers[0].weights)
        train(gated)
        for start, own, share in zip(before, gated.layers[0].weights, values):
            self.assertEqual(start == own, share == 0.0)

    def test_rewards(self) -> None:
        def train(model: MultilayerGLE) -> None:
            learner = ActorCritic(model, 2, dt=0.1, tau_m=0.1, tau_r=0.1, actor_learning_rate=0.1,
                                  critic_learning_rate=0.1, hidden_learning_rate=0.5, seed=2)
            # The second choice is the first that the heads, which start at zero, carry back to the network.
            for reward in (1.0, -1.0):
                learner.select_action([[[1.0, -1.0, 0.5]]])
                learner.report_reward(reward, terminated=True)

        self.check(lambda: MultilayerGLE.from_widths(1, [3, 8, 1], seed=1), train)

    def test_one_number_holds_for_a_neuron_or_a_layer(self) -> None:
        model = MultilayerGLE.from_widths(1, [2, 3, 1], seed=1)
        model.set_plasticity(0, [0.0, 0.5, 1.0])
        self.assertEqual(list(model.layers[0].plasticity), [0, 0, 0.5, 0.5, 1, 1, 0, 0.5, 1])
        model.set_plasticity(-1, 0.25)
        self.assertEqual(list(model.layers[1].plasticity), [0.25] * 4)
        model.set_plasticity(-1, None)
        self.assertEqual(len(model.layers[1].plasticity), 0)
        for copy in (model.copy(), model.with_batch(4), MultilayerGLE.from_state_dict(model.state_dict())):
            self.assertEqual(copy.layers[0].plasticity, model.layers[0].plasticity)
            self.assertEqual(len(copy.layers[1].plasticity), 0)

    def test_bad_gates_are_refused(self) -> None:
        model = MultilayerGLE.from_widths(1, [2, 3, 1], seed=1)
        for bad in ([1.0] * 4, -0.5, [float("nan")] * 3):
            with self.assertRaisesRegex(ValueError, "plasticity"):
                model.set_plasticity(0, bad)
        model.set_plasticity(0, 0.5)
        with self.assertRaisesRegex(ValueError, "CPU"):
            model.copy(device="metal")


class ActivityTests(unittest.TestCase):
    """Gates on what layers read, against finite differences."""

    def given(self, rows: int | None = None) -> dict[int, array[float]]:
        """Gates on the inputs and on the second layer's."""
        generator, size = Random(5), 1 if rows is None else rows
        return {layer: array("f", (generator.uniform(0.2, 1.5) for _ in range(size * WIDTHS[layer])))
                for layer in (0, 1)}

    def total(self, trainer: SignalTrainer, gates: dict[int, array[float]],
              inputs: memoryview[float] = INPUTS) -> float:
        rates = trainer.forward(inputs, gates=gates).cast("B").cast("f")
        return sum(map(float.__mul__, rates, SIGNALS))

    def test_gates_of_one_change_nothing_and_of_zero_shut(self) -> None:
        trainer = SignalTrainer(network(), **TIMING)
        plain = trainer.forward(INPUTS).tolist()
        self.assertEqual(trainer.forward(INPUTS, gates={1: [1.0] * WIDTHS[1]}).tolist(), plain)
        shut = trainer.forward(INPUTS, gates={0: [0.0] * WIDTHS[0]}).tolist()
        self.assertEqual(shut, trainer.forward(frames(array("f", bytes(INPUTS.nbytes)), WIDTHS[0])).tolist())

    def test_requesting_input_signals_preserves_gate_and_parameter_credit(self) -> None:
        for rows in (None, STEPS * BATCH):
            with self.subTest(rows=rows):
                gates = self.given(rows)
                trainers = [SignalTrainer(network(), **TIMING) for _ in range(2)]
                for requested in (True, False, True):
                    for trainer, want in zip(trainers, (requested, not requested)):
                        trainer.forward(INPUTS, gates=gates)
                        trainer.backward(SIGNALS, input_signals=want)
                    left, right = trainers
                    self.assertEqual(bytes(left._gradients), bytes(right._gradients))
                    for layer in gates:
                        self.assertEqual(bytes(left.gate_signals(layer)), bytes(right.gate_signals(layer)))

    def test_every_gradient_is_exact(self) -> None:
        for rows in (None, STEPS * BATCH):
            with self.subTest(rows=rows):
                model, gates = network(), self.given(rows)
                trainer = SignalTrainer(model, **TIMING)
                self.total(trainer, gates)
                below = trainer.backward(SIGNALS, input_signals=True)
                gradient = iter(list(trainer._gradients))
                for buffer in parameters(model):
                    for place in range(len(buffer)):
                        self.near(trainer, gates, buffer, place, next(gradient))
                for layer, values in gates.items():
                    asked = trainer.gate_signals(layer)
                    self.assertEqual(len(asked), len(values))
                    for place in range(0, len(values), 5):
                        self.near(trainer, gates, values, place, asked[place])
                inputs = array("f", INPUTS.cast("B").cast("f"))
                for place in range(0, len(inputs), 7):
                    self.near(trainer, gates, inputs, place, below[place], frames(inputs, WIDTHS[0]))

    def near(self, trainer: SignalTrainer, gates: dict[int, array[float]], buffer: Floats, place: int,
             found: float, inputs: memoryview[float] = INPUTS) -> None:
        kept, totals = buffer[place], []
        for nudge in (1e-2, -1e-2):
            buffer[place] = kept + nudge
            totals.append(self.total(trainer, gates, inputs))
        buffer[place] = kept
        self.assertAlmostEqual(found, (totals[0] - totals[1]) / 2e-2, delta=3e-3 * max(1.0, abs(found)))

    def test_rows_that_fill_no_batch(self) -> None:
        model = network()
        trainer = RowTrainer(model)
        rows, width = 4, WIDTHS[1]
        gates = noise(rows * width, 6)
        outputs = list(trainer.rows(noise(rows * WIDTHS[0]), gates={1: gates}))
        alone = []
        for row in range(rows):
            alone += trainer.rows(noise(rows * WIDTHS[0])[row * WIDTHS[0]:(row + 1) * WIDTHS[0]],
                                  gates={1: gates[row * width:(row + 1) * width]})
        for own, other in zip(outputs, alone):
            self.assertAlmostEqual(own, other, places=5)
        trainer.rows(noise(rows * WIDTHS[0]), gates={1: gates})
        trainer.signals[:] = noise(len(trainer.signals))
        trainer.backward()
        self.assertEqual(len(trainer.gate_signals(1)), rows * width)

    def test_a_gate_learns_to_shut_out_noise(self) -> None:
        generator, gates = Random(7), array("f", [1.0, 1.0])
        model = MultilayerGLE.from_widths(16, [2, 1], seed=1)
        model.layers[0].weights[:] = array("f", [1.0, 1.0])
        trainer = RowTrainer(model)
        for _ in range(300):
            rows = [(generator.gauss(0, 1), generator.gauss(0, 1)) for _ in range(16)]
            answers = trainer.rows(array("f", (value for row in rows for value in row)), gates={0: gates})
            trainer.signals[:] = array("f", (row[0] - answer for row, answer in zip(rows, answers)))
            trainer.backward()
            for place, asked in enumerate(trainer.gate_signals(0)):
                gates[place] += 0.1 / 16 * asked
        self.assertAlmostEqual(gates[0], 1.0, delta=0.05)
        self.assertAlmostEqual(gates[1], 0.0, delta=0.05)

    def test_bad_gates_are_refused(self) -> None:
        trainer = SignalTrainer(network(), **TIMING)
        with self.assertRaisesRegex(ValueError, "gates on layer 1"):
            trainer.forward(INPUTS, gates={1: [1.0] * 3})
        with self.assertRaisesRegex(RuntimeError, "gates"):
            trainer.gate_signals(0)
        with self.assertRaises(ValueError):
            SignalTrainer(network(), **TIMING, credit="traces").forward(INPUTS, gates={0: [1.0] * WIDTHS[0]})


if __name__ == "__main__":
    unittest.main()
