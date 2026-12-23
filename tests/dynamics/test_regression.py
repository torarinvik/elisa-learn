from __future__ import annotations

from array import array
import json
from math import isclose
import os
from random import Random
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import DenseGLE, MultilayerGLE
from dynamics.test_multilayer import INPUTS, OPTIONS, SIGNALS, WEIGHTS, model
from dynamics.test_two_layer import initial, project, reference_step

if TYPE_CHECKING:
    from elisa_learn._types import Activation, Floats


class RegressionTests(unittest.TestCase):
    device = os.environ.get("ELISA_TEST_DEVICE", "cpu")

    def test_scalar_update_uses_new_rate_and_old_weight(self) -> None:
        layer = DenseGLE(1, 1, 1, [2])
        network = MultilayerGLE([layer], device=self.device)
        loss, trajectory = network.train([[[3]]], [[[5]]], record_layer=0, **OPTIONS)
        self.assertEqual(loss, 4)
        self.assertEqual(network.device, self.device)
        if self.device != "cpu":
            self.assertGreater(network.device_metrics["seconds"], 0.)
        layer = network.layers[0]
        self.assertEqual(trajectory.tolist(), [[[3]]])
        self.assertEqual(layer.soma.tolist(), [.75])
        self.assertEqual(layer.error_state.tolist(), [.5])
        self.assertEqual(layer.errors.tolist(), [4])
        self.assertEqual(layer.feedback.tolist(), [8])
        self.assertEqual(layer.weights.tolist(), [2.75])
        self.assertEqual(layer.bias.tolist(), [.25])

    def test_multilayer_reference_and_resume(self) -> None:
        network, split = model(device=self.device), model(device=self.device)
        loss, prediction = network.train(INPUTS, SIGNALS, record_layer=-1, **OPTIONS)

        reference = [initial(weights, 2) for weights in WEIGHTS]
        squared_errors = []
        for frame, targets, observed in zip(INPUTS, SIGNALS, prediction.tolist()):
            for index, layer in enumerate(reference[:-1]):
                reference_step(layer, frame, reference[index + 1]["feedback"], OPTIONS["eta"])
                frame = layer["rates"]
            output = reference[-1]
            drives = [[sum(x * w for x, w in zip(sample, row)) + bias
                       for row, bias in zip(output["weights"], output["bias"][0])]
                      for sample in frame]
            _, rates = project(output["soma"], drives, 2., 1.)
            errors = [[target - rate for target, rate in zip(row, forecast)]
                      for row, forecast in zip(targets, rates)]
            squared_errors.extend(error * error for row in errors for error in row)
            reference_step(output, frame, errors, OPTIONS["eta"])
            self.assert_close(sum(observed, []), sum(rates, []))

        self.assert_close([loss], [sum(squared_errors) / len(squared_errors)])
        for actual, expected in zip(network.layers, reference):
            for field, matrix in expected.items():
                self.assert_close(getattr(actual, field), sum(matrix, []))

        first = split.train(INPUTS[:3], SIGNALS[:3], **OPTIONS)
        resumed = MultilayerGLE.from_state_dict(json.loads(json.dumps(split.state_dict())),
                                                 device=self.device)
        tail = resumed.train(INPUTS[3:], SIGNALS[3:], **OPTIONS)
        self.assert_close([loss], [(3 * first + 5 * tail) / 8])
        self.assertEqual(resumed.state_dict(), network.state_dict())

    @unittest.skipUnless(os.environ.get("ELISA_TEST_DEVICE") in ("metal", "cuda", "rocm"),
                         "cross-device resume needs a selected GPU backend")
    def test_portable_checkpoint_and_partial_workgroups(self) -> None:
        random = Random(233)
        batch, widths = 3, (19, 35, 5)
        initial = MultilayerGLE(DenseGLE(batch, width, outputs,
                                         [random.uniform(-.05, .05) for _ in range(width * outputs)])
                               for width, outputs in zip(widths, widths[1:])).state_dict()
        inputs = [[random.uniform(-1., 1.) for _ in range(batch * widths[0])] for _ in range(5)]
        signals = [[random.uniform(-.1, .1) for _ in range(batch * widths[-1])] for _ in range(5)]
        reference = MultilayerGLE.from_state_dict(initial)
        rates = reference.run(inputs, signals, record_layer=0, **OPTIONS).tolist()
        for first, second in (("cpu", self.device), (self.device, "cpu")):
            trainer = MultilayerGLE.from_state_dict(initial, device=first)
            trainer.run(inputs[:2], signals[:2], **OPTIONS)
            resumed = MultilayerGLE.from_state_dict(trainer.state_dict(), device=second)
            recorded = resumed.run(inputs[2:], signals[2:], record_layer=0, **OPTIONS).tolist()
            for actual, expected in zip(recorded, rates[2:]):
                self.assert_close(sum(actual, []), sum(expected, []))
            for actual, expected in zip(resumed.layers, reference.layers):
                for field in ("weights", "bias", "soma", "rates", "errors", "error_state", "feedback"):
                    self.assert_close(getattr(actual, field), getattr(expected, field))

    def test_vectorized_projection_with_immutable_chunks_and_tail_features(self) -> None:
        # Six samples leave two past the last group of four; odd widths leave an output past the last pair.
        # A layer with an activation of its own takes the general path.
        cases: tuple[tuple[int, Activation | None], ...] = ((4, None), (6, None), (6, "tanh"))
        for batch, activation in cases:
            with self.subTest(batch=batch, activation=activation):
                self.check_vectorized_projection(Random(177), batch, activation)

    def check_vectorized_projection(self, random: Random, batch: int, activation: Activation | None) -> None:
        widths = (67, 71, 5)
        steps = 9
        own: dict[str, Any] = {} if activation is None else dict(activation=activation)
        ordered = MultilayerGLE(DenseGLE(batch, width, outputs,
                                         [random.uniform(-.05, .05) for _ in range(width * outputs)],
                                         **(own if position == 0 else {}))
                                for position, (width, outputs) in enumerate(zip(widths, widths[1:])))
        fast = MultilayerGLE.from_state_dict(ordered.state_dict())

        def chunk(width: int) -> memoryview[float]:
            values = array("f", (random.uniform(-1, 1) for _ in range(steps * batch * width)))
            return memoryview(values.tobytes()).cast("f", (steps, batch, width))

        inputs, targets = chunk(widths[0]), chunk(widths[-1])
        expected_loss, expected_rates = ordered.train(inputs, targets, record_layer=-1, **OPTIONS)
        actual_loss, actual_rates = fast.train(inputs, targets, record_layer=-1,
                                               vectorized=True, **OPTIONS)
        self.assert_close([actual_loss], [expected_loss])
        self.assert_close(actual_rates.cast("B").cast("f"), expected_rates.cast("B").cast("f"))
        for actual, expected in zip(fast.layers, ordered.layers):
            for field in ("weights", "bias", "soma", "rates", "errors", "error_state", "feedback"):
                self.assert_close(getattr(actual, field), getattr(expected, field))

    def assert_close(self, actual: Floats | list[float], expected: Floats | list[float]) -> None:
        self.assertEqual(len(actual), len(expected))
        for value, reference in zip(actual, expected):
            self.assertTrue(isclose(value, reference, rel_tol=2e-6, abs_tol=2e-6),
                            (value, reference))
