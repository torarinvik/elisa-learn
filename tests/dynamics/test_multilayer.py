from __future__ import annotations

import json
from math import isclose
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE
from dynamics.test_two_layer import initial, reference_step

if TYPE_CHECKING:
    from elisa_learn._types import Device


WEIGHTS = ([[1., 0.], [0., 1.], [.5, -.5]],
           [[.5, -1., .25]], [[.5], [-.25]])
OPTIONS: dict[str, Any] = dict(dt=.25, tau_m=2., tau_r=1., eta=.0625)
INPUTS = [[[step / 8, 2.], [-1., (step - 2) / 4]] for step in range(8)]
SIGNALS = [[[.5, -step / 16], [-.25, .125]] for step in range(8)]


def model(*, device: Device = "cpu") -> MultilayerGLE:
    return MultilayerGLE((DenseGLE(2, len(weights[0]), len(weights), weights)
                          for weights in WEIGHTS), device=device)


class MultilayerTests(unittest.TestCase):
    def test_reference_and_checkpoint(self) -> None:
        whole, chunked = model(), model()
        reference = [initial(weights, 2) for weights in WEIGHTS]
        trajectory = whole.run(INPUTS, SIGNALS, record_layer=1, **OPTIONS)
        for snapshot, inputs, signals in zip(trajectory.tolist(), INPUTS, SIGNALS):
            for position, layer in enumerate(reference):
                incoming = signals if position == len(reference) - 1 else reference[position + 1]["feedback"]
                reference_step(layer, inputs, incoming, OPTIONS["eta"])
                inputs = layer["rates"]
            for actual, expected in zip(sum(snapshot, []), sum(reference[1]["rates"], [])):
                self.assertTrue(isclose(actual, expected, rel_tol=2e-6, abs_tol=2e-6))
        for actual, expected in zip(whole.layers, reference):
            for field, matrix in expected.items():
                self.assertEqual(len(getattr(actual, field)), len(sum(matrix, [])))
                for x, y in zip(getattr(actual, field), sum(matrix, [])):
                    self.assertTrue(isclose(x, y, rel_tol=2e-6, abs_tol=2e-6), (field, x, y))

        initial_chunk = chunked.run(INPUTS[:3], SIGNALS[:3], record_layer=1, **OPTIONS)
        checkpoint = json.loads(json.dumps(chunked.state_dict()))
        remaining = chunked.run(INPUTS[3:], SIGNALS[3:], record_layer=1, **OPTIONS)
        resumed = MultilayerGLE.from_state_dict(checkpoint)
        live = resumed.layers[1].rates_view
        after_resume = resumed.run(INPUTS[3:], SIGNALS[3:], record_layer=1, **OPTIONS)
        self.assertEqual(trajectory.tolist(), initial_chunk.tolist() + remaining.tolist())
        self.assertEqual(after_resume, remaining)
        self.assertEqual(live.tolist(), trajectory.tolist()[-1])
        self.assertTrue(trajectory.readonly)
        self.assertEqual(resumed.state_dict(), whole.state_dict())
        self.assertEqual(chunked.state_dict(), whole.state_dict())

    def test_empty_chunks(self) -> None:
        network = model()
        before = network.state_dict()
        self.assertIsNone(network.run([], [], **OPTIONS))
        self.assertEqual(network.run([], [], record_layer=0, **OPTIONS).tolist(), [])
        self.assertEqual(before, network.state_dict())

    def test_invalid_chunk_leaves_state_intact(self) -> None:
        network = model()
        before = network.state_dict()
        with self.assertRaisesRegex(ValueError, r"signals\[1\]"):
            network.run(INPUTS[:2], [SIGNALS[0], [[0]]], **OPTIONS)
        with self.assertRaises(ValueError):
            network.run(INPUTS[:2], SIGNALS[:1], **OPTIONS)
        self.assertEqual(before, network.state_dict())

    def test_numpy_strided_inputs(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        inputs = np.zeros((len(INPUTS), 2, 4), dtype=np.float32)[:, :, ::2]
        inputs[:] = INPUTS
        inputs.setflags(write=False)
        signals = np.array(SIGNALS, dtype=np.float32)
        actual, expected = model(), model()
        self.assertIsNone(actual.run(inputs, signals, **OPTIONS))
        expected.run(INPUTS, SIGNALS, **OPTIONS)
        self.assertEqual(actual.state_dict(), expected.state_dict())
        with self.assertRaisesRegex(TypeError, r"signals.*FP32"):
            actual.run(inputs, signals.astype(np.float64), **OPTIONS)
