"""The Python binding against the C header, the Elisa caller and the C caller. Run it with `make test-library`."""

from __future__ import annotations

import os
import re
import tempfile
import threading
import unittest
from array import array
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from random import Random

from elisa_learn import _schedules as schedules
from elisa_learn.estimation import _ridge_learner as binding
from elisa_learn.estimation import Cancellation, RidgeCancelled, RidgeError, RidgeLearner, Rounding

BUILD = Path(__file__).resolve().parents[2] / "build"
WIDTH, OUTPUTS, FIRST, ROWS = 24, 3, 300, 633
# A learner that drops what rounding takes ends at twice this and more.
LARGEST_ERROR = 1.6e-11
KINDS = {
    "uint32_t *": "LP_c_uint", "const uint32_t *": "LP_c_uint", "uint64_t": "c_ulong", "uint64_t *": "LP_c_ulong",
    "const uint64_t *": "LP_c_ulong", "size_t": "c_ulong", "uint32_t": "c_uint",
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
        for contents in (b"", whole[:-1], whole + b"\0", bytes(flipped), b"ELRIDGE3" + whole[8:]):
            path.write_bytes(contents)
            with self.assertRaises(RidgeError) as raised:
                RidgeLearner.load(path)
            self.assertEqual(raised.exception.status, 7)
        with self.assertRaises(RidgeError) as raised:
            RidgeLearner.load(self.folder / "missing")
        self.assertEqual(raised.exception.status, 6)

    def test_a_checkpoint_holds_the_choice(self) -> None:
        numbers = WIDTH * (WIDTH + 1) // 2 + 2 * WIDTH * OUTPUTS
        low_parts = WIDTH * (WIDTH + 1) // 2 + WIDTH * OUTPUTS
        for rounding, magic, cells in ((Rounding.DROPPED, b"ELRIDGE1", numbers), (Rounding.KEPT, b"ELRIDGE2", numbers + low_parts)):
            with self.subTest(rounding=rounding):
                learner = RidgeLearner(WIDTH, OUTPUTS, 0.5, rounding)
                self.taught(learner, 0, FIRST)
                learner.save(self.folder / "half")
                contents = (self.folder / "half").read_bytes()
                self.assertEqual((contents[:8], len(contents)), (magic, 8 * (6 + cells) + 32))
                resumed = RidgeLearner.load(self.folder / "half")
                self.assertEqual((learner.rounding, resumed.rounding), (rounding, rounding))
                for each in (learner, resumed):
                    self.taught(each, FIRST, ROWS)
                self.assertEqual(resumed._cells, learner._cells)
                # The bytes of one kind are not taken for the other.
                body = {b"ELRIDGE1": b"ELRIDGE2", b"ELRIDGE2": b"ELRIDGE1"}[magic] + contents[8:-32]
                (self.folder / "half").write_bytes(body + sha256(body).digest())
                with self.assertRaises(RidgeError) as raised:
                    RidgeLearner.load(self.folder / "half")
                self.assertEqual(raised.exception.status, 7)

    def test_how_rows_are_divided_changes_no_bit(self) -> None:
        for rounding in Rounding:
            found = set()
            for count in (1, 7, 8, 32, 40, 257, ROWS):
                learner = RidgeLearner(WIDTH, OUTPUTS, 0.5, rounding)
                for first in range(0, ROWS, count):
                    self.taught(learner, first, min(first + count, ROWS))
                learner.solve()
                found.add(learner._cells.tobytes())
            self.assertEqual(len(found), 1, rounding)

    def test_learners_of_different_kinds_are_not_merged(self) -> None:
        learners = [RidgeLearner(WIDTH, OUTPUTS, 0.5, rounding) for rounding in Rounding]
        for learner, other in (learners, learners[::-1]):
            before = learner._cells.tobytes()
            with self.assertRaisesRegex(RidgeError, "keeps what rounding takes") as raised:
                learner.merge(other)
            self.assertEqual((raised.exception.status, learner._cells.tobytes()), (44, before))

    def test_keeping_what_rounding_takes_keeps_the_accuracy(self) -> None:
        random, width, rows, penalty = Random(7), 6, 2400, 2.0**-20
        shared = [random.gauss(0, 1) for _ in range(rows)]
        features = array("d", (base + random.gauss(0, 1) / 1024 for base in shared for _ in range(width)))
        responses = array("d", (random.gauss(0, 1) for _ in range(rows)))
        exact = self.solved(features, responses, width, penalty)

        def error(shares: int, calls: tuple[int, ...]) -> float:
            learners = []
            for share in range(shares):
                learner, place, last = RidgeLearner(width, 1, penalty, Rounding.KEPT), share * rows // shares, (share + 1) * rows // shares
                learner.share(shares)
                for part, count in enumerate(calls, 1):
                    stop = last if part == len(calls) else place + (last - place) // 2
                    while place < stop:
                        following = min(place + count, stop)
                        learner.observe(memoryview(features)[place * width:following * width],
                                        memoryview(responses)[place:following])
                        place = following
                learners.append(learner)
            for other in learners[1:]:
                learners[0].merge(other)
            learners[0].solve()
            return max(abs(found - weight) for found, weight in zip(learners[0].coefficients(), exact))

        for shares, calls in ((1, (1,)), (1, (8,)), (1, (40,)), (1, (512,)), (1, (512, 1, 40)), (3, (512, 1, 40))):
            with self.subTest(shares=shares, calls=calls):
                self.assertLess(error(shares, calls), LARGEST_ERROR)

    @staticmethod
    def solved(features: array, responses: array, width: int, penalty: float) -> list[float]:
        """The coefficients in exact arithmetic."""
        lines = [[*map(Fraction, features[first:first + width]), Fraction(response)]
                 for first, response in zip(range(0, len(features), width), responses)]
        system = [[sum(line[row] * line[column] for line in lines) + (Fraction(penalty) if row == column else 0)
                   for column in range(width + 1)] for row in range(width)]
        for pivot in range(width):
            system[pivot] = [value / system[pivot][pivot] for value in system[pivot]]
            for row in range(width):
                if row != pivot:
                    system[row] = [value - system[row][pivot] * other for value, other in zip(system[row], system[pivot])]
        return [float(row[width]) for row in system]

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
