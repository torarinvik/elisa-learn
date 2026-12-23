"""Exercise the generated native signature with the public layer's typed buffers."""

from __future__ import annotations

from array import array
from collections import UserList
from unittest import TestCase

from elisa_learn import DenseGLE, _cpu


class NativeInterface(TestCase):
    def test_writable_state_and_readonly_input(self) -> None:
        weights: UserList[list[float]] = UserList([[2., -1.]])
        layer = DenseGLE(1, 2, 1, weights)
        inputs = memoryview(array("f", [3., 1.])).toreadonly()
        updated = _cpu.advance(layer.weights, layer.bias, layer.soma, layer.error_state,
                               layer.rates, layer.errors, layer.feedback, inputs, [1.],
                               layer.batch, layer.inputs, layer.outputs, 1, 1., 1., 1., .25)
        self.assertTrue(updated)
        self.assertEqual(layer.rates_view.tolist(), [[5.]])
        self.assertEqual(layer.weights.tolist(), [2.75, -.75])

    def test_pair_accepts_layer_records(self) -> None:
        hidden = DenseGLE(1, 1, 1, [1.])
        output = DenseGLE(1, 1, 1, [2.])
        self.assertTrue(_cpu.advance_pair(hidden, output, [1.], [.5], 1, 1, 1, 1,
                                          2, 1., 1., 1., 0.))
        self.assertEqual(hidden.errors.tolist(), [1.])
        self.assertEqual(output.rates.tolist(), [2.])

    def test_pair_releases_both_records_after_late_conversion_failure(self) -> None:
        hidden = DenseGLE(1, 1, 1, [1.])
        output = DenseGLE(1, 1, 1, [2.])
        with self.assertRaisesRegex(TypeError, r"output.*\.feedback.*writable.*f32"):
            _cpu.advance_pair(hidden, {
                "weights": output.weights, "bias": output.bias, "soma": output.soma,
                "error_state": output.error_state, "rates": output.rates,
                "errors": output.errors, "feedback": bytes(4),
            }, [1.], [.5], 1, 1, 1, 1, 2, 1., 1., 1., 0.)
        self.assertEqual(hidden.rates.tolist(), [0.])
        for layer in (hidden, output):
            for field in (layer.weights, layer.bias, layer.soma, layer.error_state,
                          layer.rates, layer.errors, layer.feedback):
                field.append(0.)  # An unreleased buffer export prevents resizing.
