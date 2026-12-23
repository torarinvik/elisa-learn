"""The CPU takes four samples, or four outputs, at a time; the bits match taking them one by one."""

from __future__ import annotations

from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:
    from array import array

    from elisa_learn._types import Activation, Dynamics


SETTINGS: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
# Widths that take pieces of sixteen, eight and four lanes, each with a remainder.
WIDTHS = (20, 37, 18, 10, 6, 5)
ACTIVATIONS: tuple[Activation, ...] = ("tanh", "linear", "linear", "tanh", "linear")
# Four samples go together, and two go alone.
BATCH, STEPS = 6, 4
FIELDS = ("soma", "error_state", "rates", "errors", "feedback")


def matrix(random: Random, rows: int, columns: int) -> list[float]:
    return [random.uniform(-.4, .4) for _ in range(rows * columns)]


def frames(random: Random, batch: int, width: int, steps: int = STEPS) -> list[list[list[float]]]:
    return [[[random.uniform(-1, 1) for _ in range(width)] for _ in range(batch)] for _ in range(steps)]


def network(parameters: list[tuple[int, int, list[float], list[float]]], batch: int,
            activations: tuple[Activation, ...] = ACTIVATIONS) -> MultilayerGLE:
    return MultilayerGLE([DenseGLE(batch, inputs, outputs, weights, bias=bias, activation=activation)
                          for (inputs, outputs, weights, bias), activation in zip(parameters, activations)])


def parameters(random: Random, widths: tuple[int, ...] = WIDTHS) -> list[tuple[int, int, list[float], list[float]]]:
    return [(inputs, outputs, matrix(random, outputs, inputs), matrix(random, 1, outputs))
            for inputs, outputs in zip(widths, widths[1:])]


def sample_rows(values: array[float], sample: int, width: int) -> list[float]:
    return list(values[sample * width:(sample + 1) * width])


class BlockedSampleTests(unittest.TestCase):
    def check_each_sample_runs_as_it_would_alone(self, supervised: bool, activations: tuple[Activation, ...],
                                                 widths: tuple[int, ...] = WIDTHS) -> None:
        random = Random(3 + supervised)
        shared = parameters(random, widths)
        inputs, signals = frames(random, BATCH, widths[0]), frames(random, BATCH, widths[-1])
        together = network(shared, BATCH, activations)
        call = together.train if supervised else together.run
        call(inputs, signals, eta=0., **SETTINGS)
        for sample in range(BATCH):
            alone = network(shared, 1, activations)
            (alone.train if supervised else alone.run)([[frame[sample]] for frame in inputs],
                                                       [[frame[sample]] for frame in signals], eta=0., **SETTINGS)
            for position, (grouped, single) in enumerate(zip(together.layers, alone.layers)):
                for field in FIELDS:
                    width = single.inputs if field == "feedback" else single.outputs
                    with self.subTest(sample=sample, layer=position, field=field):
                        self.assertEqual(sample_rows(getattr(grouped, field), sample, width),
                                         list(getattr(single, field)))

    def test_driven_samples_match_one_by_one(self) -> None:
        self.check_each_sample_runs_as_it_would_alone(False, ACTIVATIONS)

    def test_trained_samples_match_one_by_one(self) -> None:
        self.check_each_sample_runs_as_it_would_alone(True, ACTIVATIONS)
        self.check_each_sample_runs_as_it_would_alone(True, ("relu", "linear", "elu", "linear", "softmax"))

    def test_narrow_layers_summed_in_order_four_samples_at_a_time_match_one_by_one(self) -> None:
        """Plain layers too narrow for a transposed copy sum four samples' drives side by side, each in order."""
        widths = (3, 8, 8, 9, 10)
        for supervised in (False, True):
            with self.subTest(supervised=supervised):
                self.check_each_sample_runs_as_it_would_alone(supervised, ("linear",) * 4, widths)

    def test_neurons_advanced_eight_at_a_time_match_one_by_one(self) -> None:
        """
        Neurons whose drives are written first advance in blocks of eight;
        fifteen and nine outputs leave neurons over a block, which advance
        one at a time. A lone sample advances each neuron as it sums it.
        """
        self.check_each_sample_runs_as_it_would_alone(False, ("linear",) * 4, (3, 15, 9, 8, 5))


class BlockedOutputTests(unittest.TestCase):
    def test_an_output_learns_the_same_bits_in_any_position(self) -> None:
        """Moving the last output first moves it between a group of four and the one-at-a-time remainder."""
        for inputs in (20, 10, 6):
            with self.subTest(inputs=inputs):
                self.check_last_output_learns_alike_first(inputs)

    def check_last_output_learns_alike_first(self, inputs: int) -> None:
        random = Random(9)
        outputs = 5
        weights, bias = matrix(random, outputs, inputs), matrix(random, 1, outputs)
        data, targets = frames(random, BATCH, inputs), frames(random, BATCH, outputs)
        order = [outputs - 1] + list(range(outputs - 1))

        def rows(values: list[float]) -> list[list[float]]:
            return [values[output * inputs:(output + 1) * inputs] for output in range(outputs)]

        def moved(rows_of_values: list[Any]) -> list[Any]:
            return [rows_of_values[output] for output in order]

        for activation in ("linear", "tanh"):
            with self.subTest(activation=activation):
                original = MultilayerGLE([DenseGLE(BATCH, inputs, outputs, weights, bias=bias, activation=activation)])
                shuffled = MultilayerGLE([DenseGLE(BATCH, inputs, outputs, sum(moved(rows(weights)), []),
                                                   bias=moved(bias), activation=activation)])
                original.train(data, targets, eta=.2, weight_decay=.1, **SETTINGS)
                shuffled.train(data, [[moved(row) for row in frame] for frame in targets], eta=.2, weight_decay=.1,
                               **SETTINGS)
                learned = original.layers[0]
                self.assertEqual(moved(rows(list(learned.weights))), rows(list(shuffled.layers[0].weights)))
                self.assertEqual(moved(list(learned.bias)), list(shuffled.layers[0].bias))


if __name__ == "__main__":
    unittest.main()
