"""Layers with sixteen outputs or more work a panel of sixteen outputs at a time; the bits match working one by one."""

from __future__ import annotations

from math import isclose
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE

if TYPE_CHECKING:

    from elisa_learn._types import Activation, Dynamics, Floats


SETTINGS: Dynamics = {"dt": .1, "tau_m": .4, "tau_r": .3}
# Four samples go together a panel at a time, and two go alone.
BATCH, STEPS = 6, 3
FIELDS = ("soma", "error_state", "rates", "errors", "feedback")


def matrix(random: Random, rows: int, columns: int) -> list[float]:
    return [random.uniform(-.4, .4) for _ in range(rows * columns)]


def frames(random: Random, batch: int, width: int) -> list[list[list[float]]]:
    return [[[random.uniform(-1, 1) for _ in range(width)] for _ in range(batch)] for _ in range(STEPS)]


def rows(values: Floats | list[float], width: int) -> list[list[float]]:
    return [list(values[start:start + width]) for start in range(0, len(values), width)]


class PanelProjectionTests(unittest.TestCase):
    def test_grouped_samples_match_samples_alone_across_input_chunks(self) -> None:
        # Cross both chunk and panel boundaries, with complete and trailing groups.
        for batch_size, inputs, outputs in ((4, 255, 15), (8, 256, 16), (9, 257, 17),
                                            (BATCH, 300, 21), (BATCH, 517, 40)):
            with self.subTest(batch=batch_size, inputs=inputs, outputs=outputs):
                random = Random(inputs + outputs)
                weights, bias = matrix(random, outputs, inputs), matrix(random, 1, outputs)
                data, targets = frames(random, batch_size, inputs), frames(random, batch_size, outputs)

                def network(batch: int) -> MultilayerGLE:
                    return MultilayerGLE([DenseGLE(batch, inputs, outputs, weights, bias=bias, activation="tanh")])

                together = network(batch_size)
                together.train(data, targets, eta=0., **SETTINGS)
                for sample in range(batch_size):
                    alone = network(1)
                    alone.train([[frame[sample]] for frame in data], [[frame[sample]] for frame in targets], eta=0.,
                                **SETTINGS)
                    grouped, single = together.layers[0], alone.layers[0]
                    for field in FIELDS:
                        width = inputs if field == "feedback" else outputs
                        with self.subTest(sample=sample, field=field):
                            self.assertEqual(rows(getattr(grouped, field), width)[sample],
                                             list(getattr(single, field)))


class PanelLearningTests(unittest.TestCase):
    def test_every_weight_steps_along_its_own_gradient(self) -> None:
        # Inputs that leave a partial group of four, and outputs that end in a partial panel.
        eta, weight_decay, outputs = .2, .1, 21
        for inputs in (18, 7, 300):
            with self.subTest(inputs=inputs):
                random = Random(inputs * 3)
                weights = matrix(random, outputs, inputs)
                data, targets = frames(random, BATCH, inputs)[:1], frames(random, BATCH, outputs)[:1]
                network = MultilayerGLE([DenseGLE(BATCH, inputs, outputs, weights)])
                network.train(data, targets, eta=eta, weight_decay=weight_decay, **SETTINGS)
                # One step learns from the errors it leaves behind.
                errors = rows(network.layers[0].errors, outputs)
                learned = rows(network.layers[0].weights, inputs)
                keep = 1 - eta * weight_decay
                for output in range(outputs):
                    for feature in range(inputs):
                        gradient = sum(errors[sample][output] * data[0][sample][feature] for sample in range(BATCH))
                        expected = weights[output * inputs + feature] * keep + eta * gradient / BATCH
                        self.assertTrue(isclose(learned[output][feature], expected, rel_tol=1e-5, abs_tol=1e-6),
                                        (output, feature))

    def test_weights_and_biases_take_their_shares_in_full_and_partial_panels(self) -> None:
        inputs, outputs = 65, 21
        random = Random(42)
        weights, bias = matrix(random, outputs, inputs), matrix(random, 1, outputs)
        data, targets = frames(random, BATCH, inputs), frames(random, BATCH, outputs)
        shares = [0., .5, 1.] * (outputs // 3)

        def step(plasticity: list[float] | None, options: dict[str, Any]) -> DenseGLE:
            layer = DenseGLE(BATCH, inputs, outputs, weights, bias=bias, plasticity=plasticity)
            network = MultilayerGLE([layer])
            network.train(data[:1], targets[:1], eta=.02, **SETTINGS, **options)
            return network.layers[0]

        for options in ({}, {"momentum": .8}, {"optimizer": "adam"}):
            with self.subTest(options=options):
                full = step(None, options)
                scaled = step(shares, options)
                for field, initial, width in (("weights", weights, inputs), ("bias", bias, 1)):
                    complete, partial = getattr(full, field), getattr(scaled, field)
                    for index, start in enumerate(initial):
                        expected = start + shares[index // width] * (complete[index] - start)
                        actual = partial[index]
                        self.assertAlmostEqual(actual, expected, delta=1e-7, msg=(field, index))

    def test_an_output_learns_the_same_bits_in_any_panel_and_lane(self) -> None:
        """Moving the last output first moves it from the last lanes of a partial panel to the first of a full one."""
        # Inputs that leave a partial group of four, and enough to need several chunks.
        for inputs in (18, 7, 300):
            for activation in ("linear", "tanh"):
                with self.subTest(inputs=inputs, activation=activation):
                    self.check_last_output_learns_alike_first(inputs, activation)

    def check_last_output_learns_alike_first(self, inputs: int, activation: Activation) -> None:
        random = Random(inputs)
        outputs = 21
        weights, bias = matrix(random, outputs, inputs), matrix(random, 1, outputs)
        data, targets = frames(random, BATCH, inputs), frames(random, BATCH, outputs)
        order = [outputs - 1] + list(range(outputs - 1))

        def moved(values: list[Any]) -> list[Any]:
            return [values[output] for output in order]

        original = MultilayerGLE([DenseGLE(BATCH, inputs, outputs, weights, bias=bias, activation=activation)])
        shuffled = MultilayerGLE([DenseGLE(BATCH, inputs, outputs, sum(moved(rows(weights, inputs)), []),
                                           bias=moved(bias), activation=activation)])
        original.train(data, targets, eta=.2, weight_decay=.1, **SETTINGS)
        shuffled.train(data, [[moved(row) for row in frame] for frame in targets], eta=.2, weight_decay=.1,
                       **SETTINGS)
        self.assertEqual(moved(rows(original.layers[0].weights, inputs)), rows(shuffled.layers[0].weights, inputs))
        self.assertEqual(moved(list(original.layers[0].bias)), list(shuffled.layers[0].bias))


if __name__ == "__main__":
    unittest.main()
