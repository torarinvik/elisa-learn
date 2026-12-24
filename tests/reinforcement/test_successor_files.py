"""Predictors saved from Python are those that the library loads, and the other way round."""

from __future__ import annotations

from array import array
from ctypes import byref
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import SuccessorPredictor
from elisa_learn._handles import Handle, done
from elisa_learn._library_calls import lend, quick, whole
from elisa_learn._prediction._successor_files import _Design, _Rule

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.375}
SEEN = [[(0.1,), (0.2,)], [(-0.4,), (0.3,)], [(0.5,), (0.0,)]]
ACTIONS = [(None, 1), (0, None), (1, 0)]
AFTER = [[(0.7,), (0.3,)], [(0.2,), (0.1,)], [(-0.2,), (0.9,)]]


class SuccessorFileTests(unittest.TestCase):
    def setUp(self) -> None:
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "predictor"

    def test_a_loaded_predictor_goes_on_where_the_saved_one_was(self) -> None:
        for descriptors in (None, ((0.5,), (-1.0,))):
            for optimizer in ("adam", "sgd"):
                options: dict[str, Any] = dict(block=2, eta=0.01, optimizer=optimizer)
                with self.subTest(descriptors=descriptors, optimizer=optimizer):
                    predictor = SuccessorPredictor(2, 1, (3, 4), 2, 1, action_descriptors=descriptors, seed=5, **TIMING)
                    predictor.train_blocks(SEEN, ACTIONS, AFTER, start=True, **options)
                    predictor.save(self.path, optimizer=optimizer)
                    found = SuccessorPredictor.load(self.path)
                    self.assertEqual(found.action_descriptors, descriptors)
                    self.assertEqual(found.network.state_dict(), predictor.network.state_dict())
                    self.assertEqual(found.train_blocks(SEEN, ACTIONS, AFTER, **options),
                                     predictor.train_blocks(SEEN, ACTIONS, AFTER, **options))
                    self.assertEqual(found.encode(SEEN).tolist(), predictor.encode(SEEN).tolist())
                    self.assertEqual(found.network.state_dict(), predictor.network.state_dict())

    def test_a_predictor_that_never_learned_can_learn_elsewhere(self) -> None:
        predictor = SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING)
        before = predictor.predict((0.1, 0.2, 0.3))
        predictor.save(self.path)
        self.assertEqual(predictor.predict((0.1, 0.2, 0.3)), before)
        self.assertEqual(SuccessorPredictor.load(self.path).predict((0.1, 0.2, 0.3)), before)

    def test_the_library_says_what_python_says_of_a_model_of_its_own(self) -> None:
        design = _Design(batch=2, inputs=1, actions=2, features=1, seed=9)
        rule = _Rule(**TIMING, momentum=0.9, second_decay=0.999, epsilon=1e-8, adam=1)
        model = Handle("successor_predictor", byref(design), byref(rule), *lend(array("Q", [6])), *lend(array("f", [0.5, -1.0])))
        done(quick("successor_predictor_observe")(model.number, *lend(array("f", [value for step in SEEN for row in step for value in row]))))
        model.save(self.path)
        found = SuccessorPredictor.load(self.path)
        self.assertEqual(found.action_descriptors, ((0.5,), (-1.0,)))
        last = [(0.5,), (0.0,)]
        done(quick("successor_predictor_observe")(model.number, *lend(array("f", [0.5, 0.0]))))
        hidden = found.encode([last]).tolist()[-1]
        for row in range(2):
            expected = array("d", bytes(16))
            done(quick("successor_predictor_expected")(model.number, whole(row), *lend(array("Q", [0, 1])), *lend(expected)))
            for (said,), wanted in zip(found.predict(hidden[row]), expected):
                self.assertAlmostEqual(said, wanted, places=6)

    def test_what_is_no_predictor_is_refused(self) -> None:
        self.path.write_bytes(b"nothing of the kind")
        with self.assertRaises(ValueError):
            SuccessorPredictor.load(self.path)
        with self.assertRaises(OSError):
            SuccessorPredictor.load(self.path.with_name("missing"))
        with self.assertRaisesRegex(ValueError, "'adam' or 'sgd'"):
            SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING).save(self.path, optimizer="momentum")  # type: ignore[arg-type]


if __name__ == "__main__":
    unittest.main()
