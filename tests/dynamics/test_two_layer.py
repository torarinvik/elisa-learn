"""Double-precision matrix reference for the staggered two-layer schedule."""

from __future__ import annotations

import copy
import pickle
from array import array
from math import isclose
from typing import Any
import unittest

from elisa_learn import DenseGLE, TwoLayerGLE


def zeros(rows: int, columns: int) -> list[list[float]]:
    return [[0.] * columns for _ in range(rows)]


def initial(weights: list[list[float]], batch: int) -> dict[str, list[list[float]]]:
    width = len(weights)
    return dict(weights=[row[:] for row in weights], bias=[[0.] * width],
                soma=zeros(batch, width), error_state=zeros(batch, width),
                feedback=zeros(batch, len(weights[0])))


def project(state: list[list[float]], target: list[list[float]], decay: float,
            prediction: float) -> tuple[list[list[float]], list[list[float]]]:
    slopes = [[(b - a) / decay for a, b in zip(row, goal)]
              for row, goal in zip(state, target)]
    def projected(time: float) -> list[list[float]]:
        return [[a + time * d for a, d in zip(row, slope)]
                for row, slope in zip(state, slopes)]
    return projected(.25), projected(prediction)


def reference_step(layer: dict[str, list[list[float]]], inputs: list[list[float]], signals: list[list[float]],
                   eta: float) -> None:
    weights = layer["weights"]
    bias, = layer["bias"]
    drives = [[sum(x * w for x, w in zip(sample, row)) + b
               for row, b in zip(weights, bias)] for sample in inputs]
    layer["soma"], layer["rates"] = project(layer["soma"], drives, 2., 1.)
    layer["error_state"], errors = project(layer["error_state"], signals, 1., 2.)
    layer["errors"] = errors
    layer["feedback"] = [[sum(e * w for e, w in zip(sample, column))
                          for column in zip(*weights)] for sample in errors]
    for row, error_column in enumerate(zip(*errors)):
        bias[row] += eta * sum(error_column) / len(inputs)
        for col, features in enumerate(zip(*inputs)):
            weights[row][col] += eta * sum(x * e for x, e in zip(features, error_column)) / len(inputs)


def state(layer: DenseGLE) -> list[bytes]:
    return [bytes(memoryview(buffer)) for buffer in layer._state_buffers()]


class CoupledDynamics(unittest.TestCase):
    def test_trajectory(self) -> None:
        first = [[1., 0.], [0., 1.], [.5, -.5]]
        second = [[.5, -1., .25]]
        for batch in (1, 2):
            inputs, signals = [[1., 2.], [-1., 1.]][:batch], [[.5], [-.25]][:batch]
            for eta in (0., .125):
                network = TwoLayerGLE(batch, 2, 3, 1, first, second)
                hidden, output = initial(first, batch), initial(second, batch)
                for step in range(6):
                    reference_step(hidden, inputs, output["feedback"], eta)
                    reference_step(output, hidden["rates"], signals, eta)
                    network.advance(inputs, signals, dt=.25, tau_m=2, tau_r=1, eta=eta)
                    for name, native, reference in (("hidden", network.hidden, hidden),
                                                     ("output", network.output, output)):
                        for field, matrix in reference.items():
                            expected = [x for row in matrix for x in row]
                            actual = list(getattr(native, field))
                            with self.subTest(batch=batch, eta=eta, step=step, layer=name, field=field):
                                self.assertEqual(len(actual), len(expected))
                                for x, y in zip(actual, expected):
                                    self.assertTrue(isclose(x, y, rel_tol=2e-6, abs_tol=2e-6), (x, y))
                network.reset_state()
                for native, reference in ((network.hidden, hidden), (network.output, output)):
                    for field in ("soma", "error_state", "rates", "errors", "feedback"):
                        self.assertFalse(any(getattr(native, field)))
                    for field in ("weights", "bias"):
                        for x, y in zip(getattr(native, field), sum(reference[field], [])):
                            self.assertAlmostEqual(x, y, places=5)

    def test_multi_step_matches_individual_calls(self) -> None:
        def network() -> TwoLayerGLE:
            return TwoLayerGLE(1, 2, 3, 1, [[1., 0.], [0., 1.], [.5, -.5]], [[.5, -1., .25]])
        chunk, singles = network(), network()
        options: dict[str, Any] = dict(dt=.25, tau_m=2, tau_r=1, eta=.125)
        chunk.advance([[1., 2.]], [[.5]], steps=8, **options)
        for _ in range(8):
            singles.advance([[1., 2.]], [[.5]], **options)
        for layer in ("hidden", "output"):
            self.assertEqual(state(getattr(chunk, layer)), state(getattr(singles, layer)))

    def test_flat_arrays_aliasing_both_layers_are_snapshotted(self) -> None:
        aliased = TwoLayerGLE(1, 1, 1, 1, [1.], [2.])
        detached = TwoLayerGLE(1, 1, 1, 1, [1.], [2.])
        for network in (aliased, detached):
            network.output.feedback[0] = .75
            network.hidden.rates[0] = -.25
        options: dict[str, Any] = dict(steps=4, dt=.25, tau_m=2, tau_r=1, eta=.125)
        aliased.advance(aliased.output.feedback, aliased.hidden.rates, **options)
        detached.advance([.75], [-.25], **options)
        self.assertEqual(state(aliased.hidden), state(detached.hidden))
        self.assertEqual(state(aliased.output), state(detached.output))

    def test_layers_with_more_than_weights_are_refused_before_a_step(self) -> None:
        network = TwoLayerGLE(1, 1, 1, 1, [1.], [2.])
        network.output.tau_m = array("f", [2.])
        with self.assertRaisesRegex(ValueError, "nothing but weights"):
            network.advance([[1.]], [[.5]], steps=2, dt=.25, tau_m=2, tau_r=1, eta=.125)
        self.assertEqual(network.hidden.soma.tolist(), [0.])

    def test_a_pickle_goes_on_as_it_would_have(self) -> None:
        network = TwoLayerGLE(1, 1, 1, 1, [1.], [2.])
        options: dict[str, Any] = dict(steps=3, dt=.25, tau_m=2, tau_r=1, eta=.125)
        network.advance([1.], [.5], **options)
        earlier = TwoLayerGLE.__new__(TwoLayerGLE)
        earlier.__setstate__({"hidden": copy.deepcopy(network.hidden), "output": copy.deepcopy(network.output)})
        for other in (pickle.loads(pickle.dumps(network)), earlier):
            other.advance([1.], [.5], **options)
            twin = copy.deepcopy(network)
            twin.advance([1.], [.5], **options)
            self.assertEqual((other.hidden.weights, other.output.rates), (twin.hidden.weights, twin.output.rates))

    def test_numpy_matrix_interop(self) -> None:
        try:
            import numpy as np
        except ImportError:
            self.skipTest("NumPy is optional")
        weights = np.eye(2, dtype=np.float32)
        network = TwoLayerGLE(2, 2, 2, 2, weights, weights)
        batch = np.arange(8, dtype=np.float32).reshape(2, 4)[:, ::2]
        batch.setflags(write=False)
        options: dict[str, Any] = dict(dt=1., tau_m=1., tau_r=1., eta=0.)
        network.advance(batch, weights, **options)
        live = np.asarray(network.output.rates_view)
        np.testing.assert_array_equal(live, batch)
        self.assertFalse(live.flags.writeable)
        with self.assertRaisesRegex(TypeError, "signals expects a native FP32 matrix"):
            network.advance(batch, weights.astype(np.float64), **options)
        np.testing.assert_array_equal(live, batch)
        network.reset_state()
        np.testing.assert_array_equal(live, np.zeros_like(batch))
