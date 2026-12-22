"""Blocked QR against incremental updates on the same independent rows."""

import importlib.util
import os
import time
import unittest
from array import array
from random import Random

from elisa_learn import _cpu


def zeros(count):
    return array("d", [0.0]) * count


@unittest.skipUnless(importlib.util.find_spec("elisa_learn.ridge_qr"), "build with make ridge-qr")
class RidgePanelTest(unittest.TestCase):
    def test_nonzero_prior_and_nearly_dependent_columns(self):
        from elisa_learn import ridge_qr

        rng = Random(43)
        for width, outputs, rows in [(1, 3, 1), (7, 2, 257), (9, 5, 3), (65, 3, 64)]:
            columns = width + outputs
            upper = array("d", (1.0 if i == j else 0.2 for i in range(width) for j in range(i, width)))
            targets = array("d", [0.25]) * (width * outputs)
            features = array("d", (1 + 1e-10 * rng.uniform(-1, 1) for _ in range(width * rows)))
            responses = array("d", (rng.uniform(-1, 1) for _ in range(outputs * rows)))
            reference = upper[:], targets[:]
            _cpu.ridge_update(*reference, width, features[:], responses[:])
            ridge_qr.update(upper, targets, width, features, responses,
                            zeros((width + rows) * columns), zeros(columns), zeros(64 * columns))
            for actual, expected in zip((upper, targets), reference):
                for x, y in zip(actual, expected):
                    self.assertAlmostEqual(x, y, delta=1e-10)

    @unittest.skipUnless(hasattr(time, "CLOCK_THREAD_CPUTIME_ID"), "requires thread clock")
    def test_measured_update_matches_update_and_checks_clock_storage(self):
        from elisa_learn import ridge_qr

        buffers = [array("d", [1.0]) * 1024, zeros(1024), zeros(2050), zeros(2), zeros(128)]
        upper, targets = array("d", [1]), zeros(1)
        expected = upper[:], targets[:]
        ridge_qr.update(*expected, 1, *buffers)
        clock = time.CLOCK_THREAD_CPUTIME_ID
        with self.assertRaises(ridge_qr.RidgeError):
            ridge_qr.measured_update(upper, targets, 1, *buffers, clock, array("Q"))
        elapsed = array("Q", [0])
        ridge_qr.measured_update(upper, targets, 1, *buffers, clock, elapsed)
        self.assertEqual((upper, targets), expected)
        self.assertGreater(elapsed[0], 0)

    def test_invalid_storage_and_nonfinite_inputs_leave_prior_intact(self):
        from elisa_learn import ridge_qr

        for index in range(5):
            upper, targets = array("d", [2, 1, 3]), array("d", [1, 1])
            buffers = [zeros(4), zeros(2), zeros(12), zeros(3), zeros(3)]
            if index < 2:
                buffers[index][0] = float("nan")
            else:
                buffers[index].pop()
            with self.assertRaises(ridge_qr.RidgeError):
                ridge_qr.update(upper, targets, 2, *buffers)
            self.assertEqual(upper.tolist(), [2, 1, 3])
            self.assertEqual(targets.tolist(), [1, 1])


class FactorMergeTest(unittest.TestCase):
    def check_panel(self, *, cuda):
        if cuda:
            from elisa_learn import ridge_cuda as backend
        else:
            from elisa_learn import ridge_qr as backend

        rng = Random(19)
        width, outputs, rows = 17, 5, 401
        columns = width + outputs
        prior = array("d", (1.0 if i == j else 0.01
                            for i in range(width) for j in range(i, width)))
        start = array("d", [0.125]) * (width * outputs)
        features = array("d", (1 + rng.uniform(-1e-9, 1e-9) for _ in range(width * rows)))
        labels = array("d", (rng.uniform(-1, 1) for _ in range(outputs * rows)))
        expected, projected = prior[:], start[:]
        _cpu.ridge_update(expected, projected, width, features[:], labels[:])
        reference = zeros(len(start))
        _cpu.ridge_coefficients(expected, projected, width, reference)

        def fit(operation, left, data, height, solve):
            panel = zeros(height * columns)
            weights = zeros(len(start) if solve else 0)
            args = (*left, width, *data, panel)
            if cuda:
                metrics = zeros(3)
                operation(*args, 0, zeros(len(weights)), weights, metrics)
                self.assertGreater(metrics[0], 0)
                self.assertGreater(metrics[2], len(panel) * 8)
                self.assertEqual(metrics[1] > 0, solve)
            else:
                operation(*args, zeros(columns), zeros(64 * columns))
                if solve:
                    backend.coefficients(*left, width, weights)
            if solve:
                for before, after in zip((*expected, *projected, *reference),
                                         (*left[0], *left[1], *weights), strict=True):
                    self.assertAlmostEqual(before, after, delta=1e-9)

        fit(backend.update, (prior[:], start[:]), (features, labels), width + rows, True)
        states = []
        for first, end in ((0, 3), (3, rows)):
            state = tuple(array("d", (v / 2**0.5 for v in values)) for values in (prior, start))
            fit(backend.update, state, (features[first * width:end * width], labels[first * outputs:end * outputs]),
                width + end - first, False)
            states.append(state)
        fit(backend.merge, states[0], states[1], width * 2, True)

    @unittest.skipUnless(importlib.util.find_spec("elisa_learn.ridge_qr"), "build with make ridge-qr")
    def test_cpu_merge(self):
        self.check_panel(cuda=False)

    @unittest.skipUnless(os.environ.get("ELISA_TEST_DEVICE") == "cuda", "requires CUDA")
    def test_cuda_merge(self):
        self.check_panel(cuda=True)

    @unittest.skipUnless(importlib.util.find_spec("elisa_learn.ridge_qr"), "build with make ridge-qr")
    def test_merge_rejects_invalid_factors_before_updating(self):
        from elisa_learn import ridge_qr

        for right in ([1, 2], [1, 2, 0], [1, float("inf"), 3]):
            left, targets = array("d", [2, 1, 3]), array("d", [1, 1])
            with self.assertRaises(ridge_qr.RidgeError):
                ridge_qr.merge(left, targets, 2, array("d", right), zeros(2),
                               zeros(12), zeros(3), zeros(3))
            self.assertEqual(left.tolist(), [2, 1, 3])
            self.assertEqual(targets.tolist(), [1, 1])

    @unittest.skipUnless(os.environ.get("ELISA_TEST_DEVICE") == "cuda", "requires CUDA")
    def test_unavailable_ordinal_does_not_fall_back(self):
        from elisa_learn import ridge_cuda

        upper, targets = array("d", [1]), array("d", [2])
        with self.assertRaisesRegex(ridge_cuda.RidgeError, "Backend"):
            ridge_cuda.update(upper, targets, 1, zeros(1), zeros(1), zeros(4),
                              2147483647, zeros(1), zeros(1), zeros(3))
        self.assertEqual(upper.tolist(), [1])
        self.assertEqual(targets.tolist(), [2])
