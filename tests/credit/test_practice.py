"""Learning from many examples in one native call."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE, RowTrainer
from elisa_learn._credit._buffers import frames_view
from elisa_learn.objectives import (ChoiceLikelihood, MixtureLikelihood, NormalLikelihood, Sparsity,
                                                 SquaredError, YesNoLikelihood)

if TYPE_CHECKING:
    from elisa_learn.objectives._objective import Objective

EXAMPLES, INPUTS = 20, 3


def network(outputs: int, seed: int = 1) -> MultilayerGLE:
    return MultilayerGLE([DenseGLE.initialized(8, INPUTS, 10, activation="tanh", seed=seed),
                          DenseGLE.initialized(8, 10, outputs, seed=seed + 1)])


def parameters(model: MultilayerGLE) -> list[float]:
    return [value for layer in model.layers for values in (layer.weights, layer.bias) for value in values]


def step_by_step(trainer: RowTrainer, inputs: array[float], targets: array[float],
                 objective: Objective, *,
                 eta: float, epochs: int, batch: int, name: str = "targets") -> list[float]:
    """What fit() should do, where it keeps the examples in order."""
    losses, width, wanted = [], trainer.network.layers[-1].outputs, len(targets) // EXAMPLES
    for _ in range(epochs):
        total = 0.0
        for first in range(0, EXAMPLES, batch):
            rows = min(batch, EXAMPLES - first)
            answers = trainer.rows(inputs[first * INPUTS:(first + rows) * INPUTS])
            total += rows / EXAMPLES * objective.add(frames_view(answers, (rows, width)), trainer.signals,
                                                     **{name: targets[first * wanted:(first + rows) * wanted]})
            trainer.learn(eta)
        losses.append(total)
    return losses


class PracticeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.random = Random(5)
        self.inputs = self.numbers(EXAMPLES * INPUTS)

    def numbers(self, size: int) -> array[float]:
        return array("f", (self.random.gauss(0, 1) for _ in range(size)))

    def assert_same_steps(self, objective: Objective, outputs: int, targets: array[float], name: str = "targets",
                          **options: Any) -> None:
        """fit() must learn as steps taken one at a time would."""
        slow, quick = (RowTrainer(network(outputs), **options) for _ in range(2))
        how: dict[str, Any] = dict(eta=0.02, epochs=3, batch=6)
        expected = step_by_step(slow, self.inputs, targets, objective, name=name, **how)
        losses = quick.fit(self.inputs, targets, objective, shuffled=False, **how)
        for loss, wanted in zip(losses, expected):
            self.assertAlmostEqual(loss, wanted, places=5)
        for value, wanted in zip(parameters(quick.network), parameters(slow.network)):
            self.assertAlmostEqual(value, wanted, places=5)
        self.assertEqual(quick.network._adam_steps, slow.network._adam_steps)

    def test_native_prediction_counts_one_logical_step_only_on_success(self) -> None:
        from elisa_learn._layers import _cpu_backend

        trainer = RowTrainer(network(1), optimizer="adam")
        expected = list(RowTrainer(network(1)).rows(self.inputs))
        before = parameters(trainer.network)

        def predict(layers: list[dict[str, Any]], models: list[dict[str, Any]], threads: int,
                    inputs: array[float]) -> list[float]:
            rates = array("f", [0]) * (11 * EXAMPLES)
            timing = dict(batch=EXAMPLES, steps=1, dt=1.0, tau_m=1.0, tau_r=1.0, elapsed=array("f"),
                          gates=array("f"), threads=threads, fresh=True)
            if not _cpu_backend().run_block(layers, models, inputs, rates, timing):
                raise ValueError("wrong size")
            return list(rates[-EXAMPLES:])

        with self.assertRaises(ValueError):
            trainer.rows_native(predict, array("f"))
        self.assertEqual(trainer.rows_native(predict, self.inputs), expected)
        self.assertEqual(parameters(trainer.network), before)
        self.assertEqual(trainer.network._steps, 1)
        self.assertEqual(trainer.network._adam_steps, 0)

    def test_native_loop_continues_adam_and_returns_its_result(self) -> None:
        from elisa_learn._layers import _cpu_backend

        direct = RowTrainer(network(1), optimizer="adam")
        custom = RowTrainer(network(1), optimizer="adam")
        targets = self.numbers(EXAMPLES)
        objective = SquaredError()

        def train(layers: list[dict[str, Any]], models: list[dict[str, Any]], pace: dict[str, Any], count: int,
                  threads: int, steps: int, inputs: array[float]) -> array[float]:
            losses = array("d", [0.0]) * steps
            practice = dict(rows=EXAMPLES, count=count, threads=threads, shuffled=False, seed=0)
            if not _cpu_backend().practise_rows(layers, models, inputs, targets, objective._goal(),
                                                practice, pace, losses, 0, 0.0, array("Q", [0])):
                raise ValueError("bad examples")
            return losses

        with self.assertRaises(ValueError):
            custom.fit_native(train, array("f"), eta=0.01, steps=1)
        for steps in (3, 2):
            expected = direct.fit(self.inputs, targets, objective, eta=0.01, epochs=steps,
                                  batch=EXAMPLES, shuffled=False)
            self.assertEqual(custom.fit_native(train, self.inputs, eta=0.01, steps=steps), expected)
            self.assertEqual(parameters(custom.network), parameters(direct.network))
            self.assertEqual(custom.network._steps, direct.network._steps)
            self.assertEqual(custom.network._adam_steps, direct.network._adam_steps)

    def test_stopping_matches_a_fixed_prefix_including_partial_batches(self) -> None:
        from unittest.mock import patch
        from elisa_learn._credit import _calls

        targets = self.numbers(EXAMPLES)
        options: dict[str, Any]
        for options in ({}, {"momentum": 0.8}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                fixed, stopped = (RowTrainer(network(1), **options) for _ in range(2))
                args = self.inputs, targets, SquaredError()
                settings: dict[str, Any] = dict(eta=0.001, batch=6, seed=19)
                expected = fixed.fit(*args, epochs=4, **settings)
                with patch.object(_calls, "quick", wraps=_calls.quick) as train:
                    actual = stopped.fit(*args, epochs=15, patience=3, min_delta=100, **settings)
                    train.assert_called_once_with("credit_fit_rows")
                self.assertEqual(actual, expected)
                self.assertEqual(stopped.network._steps, 16)
                self.assertEqual(stopped.network.state_dict(), fixed.network.state_dict())
                self.assertEqual(stopped.fit(*args, epochs=2, **settings), fixed.fit(*args, epochs=2, **settings))

    def test_patience_resets_only_after_a_sufficient_improvement(self) -> None:
        targets = self.numbers(EXAMPLES)
        settings: dict[str, Any] = dict(eta=0.01, batch=6, epochs=30, seed=8)
        args = self.inputs, targets, SquaredError()
        losses = RowTrainer(network(1)).fit(*args, **settings)
        delta = (losses[0] - losses[-1]) / 5
        best = 0
        for epoch, loss in enumerate(losses):
            if loss < losses[best] - delta:
                best = epoch
            if epoch - best == 3:
                break
        self.assertGreater(best, 0)
        self.assertLess(epoch + 1, len(losses))
        actual = RowTrainer(network(1)).fit(*args, patience=3, min_delta=delta, **settings)
        self.assertEqual(actual, losses[:epoch + 1])

    def test_invalid_stopping_policy_leaves_parameters_untouched(self) -> None:
        trainer = RowTrainer(network(1), optimizer="adam")
        before = trainer.network.state_dict()
        options: dict[str, Any]
        for options in (dict(patience=0), dict(patience=-1), dict(min_delta=-1),
                        dict(min_delta=float("nan")), dict(min_delta=float("inf"))):
            with self.assertRaises(ValueError):
                trainer.fit(self.inputs, self.numbers(EXAMPLES), SquaredError(), eta=0.01, **options)
        self.assertEqual(trainer.network.state_dict(), before)

    def test_steps_are_those_taken_one_at_a_time(self) -> None:
        options: dict[str, Any]
        for options in (dict(), dict(momentum=0.9, nesterov=True, weight_decay=0.01), dict(optimizer="adam")):
            with self.subTest(**options):
                self.assert_same_steps(SquaredError(), 2, self.numbers(EXAMPLES * 2), **options)

    def test_every_aim_teaches_as_it_does_alone(self) -> None:
        chosen = array("f", (float(place % 4 == row % 4) for row in range(EXAMPLES) for place in range(4)))
        shared = array("f", [0.5, 0.0, 0.5, 0.0] * EXAMPLES)
        for objective, outputs, targets, name in (
                (SquaredError(0.5, precision=[1.0, 2.0]), 2, self.numbers(EXAMPLES * 2), "targets"),
                (NormalLikelihood(even=0.5), 4, self.numbers(EXAMPLES * 2), "targets"),
                (MixtureLikelihood(3), 15, self.numbers(EXAMPLES * 2), "targets"),
                (ChoiceLikelihood(), 4, chosen, "answers"),
                (ChoiceLikelihood(any_right=True), 4, shared, "answers"),
                (YesNoLikelihood(), 4, chosen, "targets")):
            with self.subTest(objective=type(objective).__name__):
                self.assert_same_steps(objective, outputs, targets, name)

    def test_a_new_order_each_time_still_learns(self) -> None:
        inputs = self.numbers(400 * INPUTS)
        targets = array("f", (inputs[INPUTS * row] - inputs[INPUTS * row + 1] for row in range(400)))
        trainer = RowTrainer(network(1), optimizer="adam")
        losses = trainer.fit(inputs, targets, SquaredError(), eta=0.01, epochs=30)
        self.assertLess(losses[-1], 0.02 * losses[0])
        again = RowTrainer(network(1), optimizer="adam")
        self.assertEqual(again.fit(inputs, targets, SquaredError(), eta=0.01, epochs=30), losses)
        other = RowTrainer(network(1), optimizer="adam")
        self.assertNotEqual(other.fit(inputs, targets, SquaredError(), eta=0.01, epochs=30, seed=1), losses)

    def test_what_does_not_fit_is_refused(self) -> None:
        trainer = RowTrainer(network(2))
        before = parameters(trainer.network)
        for inputs, targets in ((self.inputs[1:], self.numbers(EXAMPLES * 2)), (self.inputs, self.numbers(EXAMPLES)),
                                (array("f"), array("f")), (self.inputs, self.numbers(EXAMPLES * 2 + 1))):
            with self.assertRaises(ValueError):
                trainer.fit(inputs, targets, SquaredError(), eta=0.1)
        targets = self.numbers(EXAMPLES * 2)
        options: dict[str, Any]
        for options in (dict(batch=0), dict(epochs=0)):
            with self.assertRaises(ValueError):
                trainer.fit(self.inputs, targets, SquaredError(), eta=0.1, **options)
        with self.assertRaisesRegex(TypeError, "Sparsity"):
            trainer.fit(self.inputs, targets, Sparsity(), eta=0.1)
        with self.assertRaisesRegex(ValueError, "reverse"):
            RowTrainer(network(2), credit="traces").fit(self.inputs, targets, SquaredError(), eta=0.1)
        self.assertEqual(parameters(trainer.network), before)


if __name__ == "__main__":
    unittest.main()
