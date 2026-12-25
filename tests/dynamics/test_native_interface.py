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
