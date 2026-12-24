"""Training calls hand the library the network's number and one rule, and still see every change that a program makes."""

from __future__ import annotations

import unittest
from array import array
from typing import Any

from elisa_learn import DenseGLE, MultilayerGLE

TIMING: dict[str, Any] = {"dt": 0.1, "tau_m": 0.5, "tau_r": 0.2}
FRAMES = [[0.5, -1.0], [0.25, 0.75], [-0.5, 1.0]]
SIGNALS = [[1.0], [-0.5], [0.25]]


def network(**options: Any) -> MultilayerGLE:  # noqa: ANN401 - what from_widths takes
    return MultilayerGLE.from_widths(1, (2, 3, 1), seed=3, **options)


def state(model: MultilayerGLE) -> list[bytes]:
    return [array("f", part).tobytes() for layer in model.layers
            for part in (layer.weights, layer.bias, layer.rates, layer.velocity, layer.second_moment)]


class Rate:
    """A number that changes in place, as a tensor does."""

    def __init__(self, value: float) -> None:
        self.value = value

    def __float__(self) -> float:
        return self.value


class RunsByNumber(unittest.TestCase):
    def test_a_rate_that_changes_in_place_is_read_at_every_call(self) -> None:
        changing, plain, rate = network(), network(), Rate(0.05)
        for value in (0.05, 0.2, 0.0):
            rate.value = value
            changing.train(FRAMES, SIGNALS, **TIMING, eta=rate)  # type: ignore[arg-type]  # it converts to a float
            plain.train(FRAMES, SIGNALS, **TIMING, eta=value)
        self.assertEqual(state(changing), state(plain))

    def test_equal_settings_of_another_type_are_still_refused(self) -> None:
        model = network()
        model.train(FRAMES, SIGNALS, **TIMING, eta=0.1, momentum=0.5, nesterov=True)
        with self.assertRaisesRegex(TypeError, "nesterov expects True or False"):
            model.train(FRAMES, SIGNALS, **TIMING, eta=0.1, momentum=0.5, nesterov=1)  # type: ignore[arg-type]

    def test_what_a_program_changes_between_calls_counts_in_the_next(self) -> None:
        changed = network()
        changed.train(FRAMES, SIGNALS, **TIMING, eta=0.1)
        changed.layers[0].eta_scale = 0.0
        changed.layers[0].activation = "tanh"
        changed.layers[1].bias = array("f", [0.5])
        # A new network of copied layers has nothing from before.
        fresh = changed.copy()
        for model in (changed, fresh):
            model.train(FRAMES, SIGNALS, **TIMING, eta=0.1, optimizer="adam")
        self.assertEqual(state(changed), state(fresh))
        self.assertEqual((changed._steps, changed._adam_steps), (6, 3))

    def test_a_refused_call_changes_nothing_and_says_why(self) -> None:
        for value, words in ((0.01, "every tau_m must be at least dt"), (float("nan"), "finite tau_m and tau_r")):
            with self.subTest(value):
                model = MultilayerGLE([DenseGLE(1, 2, 3, array("f", [0.1] * 6), tau_m=array("f", [0.5] * 3)),
                                       DenseGLE(1, 3, 1, array("f", [0.1] * 3))])
                model.layers[0].tau_m[1] = value  # type: ignore[index]  # it has some
                before = state(model)
                with self.assertRaisesRegex(ValueError, words):
                    model.train(FRAMES, SIGNALS, **TIMING, eta=0.1)
                self.assertEqual((state(model), model._steps), (before, 0))
        model = MultilayerGLE([DenseGLE(1, 2, 1, array("f", [0.1] * 2), tau_m=array("f", [0.01]))])
        with self.assertRaisesRegex(ValueError, "tau_m"):
            model.train(FRAMES, SIGNALS, **TIMING, eta=0.1, optimizer="adam")
        self.assertEqual(len(model.layers[0].velocity), 0)

    def test_a_layer_of_another_size_is_refused(self) -> None:
        model = network()
        model.layers[0].outputs = 4
        with self.assertRaisesRegex(ValueError, "layers\\[0\\]"):
            model.train(FRAMES, SIGNALS, **TIMING, eta=0.1)

    def test_networks_of_the_same_layers_leave_them_where_they_are(self) -> None:
        first = network()
        alone = first.copy()
        held = first.layers[0].weights
        second = MultilayerGLE(first.layers)
        for model in (second, first, second):
            model.train(FRAMES, SIGNALS, **TIMING, eta=0.1)
            alone.train(FRAMES, SIGNALS, **TIMING, eta=0.1)
        self.assertEqual(held, first.layers[0].weights)
        self.assertEqual(state(first), state(alone))
        self.assertEqual((first._steps, second._steps), (3, 6))


if __name__ == "__main__":
    unittest.main()
