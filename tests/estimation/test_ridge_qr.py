"""Blocked QR against incremental updates on the same independent rows."""

import importlib.util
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
        for width, outputs, rows in [(1, 3, 1), (7, 2, 257), (9, 5, 3)]:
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
