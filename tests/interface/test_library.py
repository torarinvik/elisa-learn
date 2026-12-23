"""The Python binding against the C header, the Elisa caller and the C caller. Run it with `make test-library`."""

from __future__ import annotations

import os
import re
import tempfile
import threading
import unittest
from array import array
from pathlib import Path

from elisa_learn import _schedules as schedules
from elisa_learn.estimation import _ridge_learner as binding
from elisa_learn.estimation import Cancellation, RidgeCancelled, RidgeError, RidgeLearner

BUILD = Path(__file__).resolve().parents[2] / "build"
WIDTH, OUTPUTS, FIRST, ROWS = 24, 3, 300, 633
KINDS = {
    "uint32_t *": "LP_c_uint", "const uint32_t *": "LP_c_uint", "uint64_t": "c_ulong", "uint64_t *": "LP_c_ulong",
    "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong",
    "double": "c_double", "double *": "LP_c_double", "const double *": "LP_c_double", "const char *": "c_char_p",
}


def lessons() -> tuple[array, array]:
    features = array("d", ((i * i * 7 + i * 3) % 1009 / 512.0 - 1.0 for i in range(ROWS * WIDTH)))
    return features, array("d", ((i * 37) % 101 / 64.0 - 1.0 for i in range(ROWS * OUTPUTS)))


@unittest.skipUnless((BUILD / "library_test" / "direct").is_file(), "run make test-library")
class LibraryTest(unittest.TestCase):
    def setUp(self) -> None:
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.features, self.responses = lessons()

    def taught(self, learner: RidgeLearner, first: int, last: int) -> None:
        learner.observe(memoryview(self.features)[first * WIDTH:last * WIDTH],
                        memoryview(self.responses)[first * OUTPUTS:last * OUTPUTS])

    def test_binding_declares_what_the_header_does(self) -> None:
        header = (BUILD / "elisa_learn.h").read_text()
        for answer, prefix, signatures in (("int32_t", "ridge", binding.SIGNATURES),
                                           ("double", "rate", schedules.RATES),
                                           ("int32_t", "plateau", schedules.PLATEAUS)):
            found = {}
            for name, parameters in re.findall(rf"^{answer} elisa_learn_{prefix}_(\w+)\((.*)\);$", header, re.MULTILINE):
                found[name] = [KINDS[re.sub(r"arg\d+(_len)?$", "", part).strip()] for part in parameters.split(", ")]
            declared = {name: [kind.__name__ for kind in kinds] for name, kinds in signatures.items()}
            self.assertEqual(found, declared)

    def test_python_elisa_and_c_write_the_same_checkpoints(self) -> None:
        learner = RidgeLearner(WIDTH, OUTPUTS, 0.5)
        self.taught(learner, 0, FIRST)
        learner.save(self.folder / "half")
        learner = RidgeLearner.load(BUILD / "library_test" / "consumer_half")
        self.taught(learner, FIRST, ROWS)
        learner.solve()
        learner.save(self.folder / "whole")
        for mine, name in (("half", "direct_half"), ("whole", "direct")):
            self.assertEqual((self.folder / mine).read_bytes(), (BUILD / "library_test" / name).read_bytes())
        self.assertEqual(sorted(os.listdir(self.folder)), ["half", "whole"])

    def test_division_of_the_rows_does_not_change_a_bit(self) -> None:
        whole, parts = (RidgeLearner(WIDTH, OUTPUTS, 0.5) for _ in range(2))
        self.taught(whole, 0, ROWS)
        self.taught(parts, 0, 512)
        self.taught(parts, 512, 512)
        self.taught(parts, 512, ROWS)
        self.assertEqual(whole._cells, parts._cells)
        self.assertEqual((parts.observations, parts.revision), (ROWS, 2))

    def test_merged_shares_match_one_learner(self) -> None:
        whole = RidgeLearner(WIDTH, OUTPUTS, 0.5)
        self.taught(whole, 0, ROWS)
        shares = [RidgeLearner(WIDTH, OUTPUTS, 0.5) for _ in range(3)]
        for learner, first, last in zip(shares, (0, 200, 200), (200, 200, ROWS)):
            learner.share(3)
            self.taught(learner, first, last)
        shares[0].merge(shares[1])
        shares[0].merge(shares[2])
        self.assertEqual(shares[0].observations, ROWS)
        for learner in (whole, shares[0]):
            learner.solve()
        for left, right in zip(whole.coefficients(), shares[0].coefficients()):
            self.assertAlmostEqual(left, right, delta=1e-12)
        predicted = whole.predict(self.features)
        error = sum((a - b) ** 2 for a, b in zip(predicted, self.responses)) / len(self.responses)
        self.assertAlmostEqual(whole.evaluate(self.features, self.responses), error, delta=1e-12)

    def test_refusals_leave_the_learner_as_it_was(self) -> None:
        learner = RidgeLearner(2, 1, 1.0)
        learner.observe(array("d", [1, 2]), array("d", [3]))
        before = learner._cells[:], learner._counts[:]
        stopped = Cancellation()
        stopped.set()
        with self.assertRaises(RidgeCancelled):
            learner.observe(array("d", [1, 2]), array("d", [3]), cancelled=stopped)
        for features, status in ((array("d", [1]), 1), (array("d", [1, float("inf")]), 2)):
            with self.assertRaises(RidgeError) as raised:
                learner.observe(features, array("d", [3]))
            self.assertEqual(raised.exception.status, status)
        with self.assertRaisesRegex(RidgeError, "solve first"):
            learner.predict(array("d", [1, 2]))
        with self.assertRaises(TypeError):
            learner.observe(array("f", [1, 2]), array("d", [3]))
        self.assertEqual((learner._cells, learner._counts), before)
        for width, outputs, penalty in ((0, 1, 1.0), (1, 0, 1.0), (1, 1, 0.0), (1, 1, float("nan")), (2**40, 2**40, 1.0)):
            with self.assertRaises(RidgeError):
                RidgeLearner(width, outputs, penalty)

    def test_damaged_checkpoints_are_refused(self) -> None:
        whole = (BUILD / "library_test" / "direct").read_bytes()
        path = self.folder / "damaged"
        flipped = bytearray(whole)
        flipped[100] ^= 1
        for contents in (b"", whole[:-1], whole + b"\0", bytes(flipped), b"ELRIDGE2" + whole[8:]):
            path.write_bytes(contents)
            with self.assertRaises(RidgeError) as raised:
                RidgeLearner.load(path)
            self.assertEqual(raised.exception.status, 7)
        with self.assertRaises(RidgeError) as raised:
            RidgeLearner.load(self.folder / "missing")
        self.assertEqual(raised.exception.status, 6)

    def test_another_thread_can_cancel(self) -> None:
        learner = RidgeLearner(256, 1, 1.0)
        features = array("d", [0.5]) * (256 * 200_000)
        responses = array("d", [1.0]) * 200_000
        stop = Cancellation()
        timer = threading.Timer(0.05, stop.set)
        timer.start()
        with self.assertRaises(RidgeCancelled):
            learner.observe(features, responses, cancelled=stop)
        timer.join()
        self.assertEqual((learner.observations, learner.revision), (0, 0))


if __name__ == "__main__":
    unittest.main()
