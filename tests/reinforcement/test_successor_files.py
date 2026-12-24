"""Predictors saved from Python are those that the library loads, and the other way round."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any
import unittest

from elisa_learn import SuccessorPredictor
from elisa_learn._handles import Handle, done
from elisa_learn._library_calls import fields, lend, quick, sizing, whole
from elisa_learn._prediction._successor_files import _Design, _Rule
from tests.backends.block_device import BLOCK_DEVICE, BLOCKS_BUILT, NOT_BUILT

if TYPE_CHECKING:
    from elisa_learn._types import Dynamics

TIMING: Dynamics = {"dt": 0.125, "tau_m": 0.625, "tau_r": 0.375}
SEEN = [[(0.1,), (0.2,)], [(-0.4,), (0.3,)], [(0.5,), (0.0,)]]
ACTIONS = [(None, 1), (0, None), (1, 0)]
AFTER = [[(0.7,), (0.3,)], [(0.2,), (0.1,)], [(-0.2,), (0.9,)]]
DEFAULT_ADAM = tuple(array("f", (0.9, 0.999, 1e-8)))


class _Plan(Structure):
    """`ElisaLearnSuccessorPlan`."""

    _fields_ = [*fields(c_uint64, "features", "actions", "block", "checkpoint", "passes"),
                *fields(c_uint32, "start", "reset", "forward", "reserved")]


def _learned(**settings: float) -> Handle:
    """A model of the library's own that learned once under these settings."""
    design = _Design(batch=2, inputs=1, actions=2, features=1, seed=9)
    model = Handle("successor_predictor", byref(design), byref(_Rule(**TIMING, **settings)), *lend(array("Q", [3])), *lend(array("f")))
    _teach(model)
    return model


def _teach(model: Handle) -> None:
    plan = _Plan(block=2, passes=1)
    codes = array("I", (0 if action is None else action + 1 for row in ACTIONS for action in row))
    done(quick("successor_predictor_learn")(model.number, c_double(0.01), byref(plan), *lend(_flat(SEEN)), *lend(codes), *lend(_flat(AFTER)),
                                            *lend(array("I")), *lend(array("Q")), *lend(array("I")), *lend(array("f")), *lend(array("d", [0.0]))))


def _flat(steps: list[list[tuple[float]]]) -> array[float]:
    return array("f", (value for step in steps for row in step for value in row))


def _kept(path: Path) -> tuple[str, tuple[float, ...]]:
    """The optimizer in a file and its settings, as the library reads them."""
    model, rule = Handle.load("successor_predictor", path), _Rule()
    room = array("f", bytes(4 * sizing("successor_predictor_described")(model.number)))
    done(quick("successor_predictor_describe")(model.number, byref(_Design()), byref(rule), *lend(room)))
    return "adam" if rule.adam else "sgd", tuple(array("f", (rule.momentum, rule.second_decay, rule.epsilon)))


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
                    predictor.save(self.path)
                    self.assertEqual(_kept(self.path)[0], optimizer)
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

    def test_a_file_names_the_optimizer_of_the_training_calls(self) -> None:
        predictor = SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING)
        predictor.save(self.path)
        self.assertEqual(_kept(self.path), ("adam", DEFAULT_ADAM))
        found = SuccessorPredictor.load(self.path)
        for _ in range(2):
            found.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01, optimizer="sgd")
        found.save(self.path)
        self.assertEqual(_kept(self.path), ("sgd", (0.0, 0.0, 0.0)))
        for source in (found, SuccessorPredictor.load(self.path), found.with_batch(2)):
            source.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01, optimizer="adam")
            with self.assertRaisesRegex(ValueError, "optimizer="):
                source.save(self.path)
            with self.assertRaisesRegex(ValueError, "optimizer="):
                source.with_batch(1).save(self.path)
            source.save(self.path, optimizer="adam")
            self.assertEqual(_kept(self.path), ("adam", DEFAULT_ADAM))

    def test_observing_is_no_learning(self) -> None:
        predictor = SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING)
        for optimizer in (None, "sgd", "sgd"):
            predictor.encode(SEEN)
            predictor.network.run(SEEN, [[(0.0, 0.0)] * 2] * 3, eta=0.0, **TIMING)
            predictor.save(self.path)
            self.assertEqual(_kept(self.path)[0], optimizer or "adam")
            predictor.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01, optimizer="sgd")

    def test_a_network_that_learned_without_its_predictor_has_an_unknown_optimizer(self) -> None:
        for first in (False, True):
            predictor = SuccessorPredictor(2, 1, (3,), 2, 1, **TIMING)
            if first:
                predictor.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01)
            predictor.network.train(SEEN, [[(0.0, 0.0)] * 2] * 3, eta=0.01, optimizer="adam", **TIMING)
            for _ in range(2):
                with self.assertRaisesRegex(ValueError, "without it"):
                    predictor.save(self.path)
                predictor.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01)

    def test_the_settings_of_a_file_are_followed_and_kept(self) -> None:
        for settings in (dict(adam=1, momentum=0.5, second_decay=0.75, epsilon=0.125), dict(momentum=0.5)):
            optimizer: Any = "adam" if "adam" in settings else "sgd"
            with self.subTest(optimizer=optimizer):
                model = _learned(**settings)
                model.save(self.path)
                kept = _kept(self.path)
                self.assertEqual(kept, (optimizer, tuple(settings.get(name, 0.0) for name in ("momentum", "second_decay", "epsilon"))))
                found = SuccessorPredictor.load(self.path)
                found.save(self.path)
                self.assertEqual(_kept(self.path), kept)
                found.train_blocks(SEEN, ACTIONS, AFTER, block=2, eta=0.01, optimizer=optimizer)
                found.save(self.path)
                self.assertEqual(_kept(self.path), kept)
                _teach(model)
                self.assertEqual(Handle.load("successor_predictor", self.path).lent("Qf")[1].tolist(), model.lent("Qf")[1].tolist())

    def test_nesterov_is_refused_and_not_left_out(self) -> None:
        _learned(momentum=0.5).save(self.path)
        # A file ends with the digest of the rest.
        words = array("Q", self.path.read_bytes()[:-32])
        place = next(place for place in range(len(words)) if words[place:place + 2].tolist() == [1, array("Q", array("d", [0.5]).tobytes())[0]])
        words[place] = 2
        self.path.write_bytes(words.tobytes() + sha256(words.tobytes()).digest())
        with self.assertRaisesRegex(ValueError, "Nesterov"):
            SuccessorPredictor.load(self.path)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_a_predictor_goes_on_on_a_gpu(self) -> None:
        device: Any = BLOCK_DEVICE
        for optimizer in ("adam", "sgd"):
            options: dict[str, Any] = dict(block=3, eta=0.01, optimizer=optimizer, start=True)
            with self.subTest(optimizer=optimizer):
                predictor = SuccessorPredictor(2, 1, (3, 4), 2, 1, seed=5, device=device, **TIMING)
                predictor.train_blocks(SEEN, ACTIONS, AFTER, **options)
                predictor.save(self.path)
                self.assertEqual(_kept(self.path)[0], optimizer)
                found = SuccessorPredictor.load(self.path, device=device)
                self.assertEqual(found.network.device, device)
                self.assertEqual(found.network.state_dict(), predictor.network.state_dict())
                self.assertEqual(found.encode(SEEN).tolist(), predictor.encode(SEEN).tolist())
                self.assertEqual(found.train_blocks(SEEN, ACTIONS, AFTER, **options),
                                 predictor.train_blocks(SEEN, ACTIONS, AFTER, **options))
                self.assertEqual(found.network.state_dict(), predictor.network.state_dict())
                replay = found.keep_replay([[(0.1,), (0.2,)]] * 2, [(0, 1)] * 2, [[(0.3,), (0.1,)]] * 2)
                found.train_replay(replay, [(0, 1)], eta=0.01, optimizer=optimizer)  # type: ignore[arg-type]
                found.save(self.path)
                self.assertEqual(_kept(self.path)[0], optimizer)

    @unittest.skipUnless(BLOCKS_BUILT, NOT_BUILT)
    def test_a_gpu_goes_on_by_the_settings_of_the_file(self) -> None:
        device: Any = BLOCK_DEVICE
        for optimizer, settings in (("adam", dict(adam=1, momentum=0.5, second_decay=0.75, epsilon=0.125)), ("sgd", dict(momentum=0.75))):
            with self.subTest(optimizer=optimizer):
                _learned(**settings).save(self.path)
                kept = _kept(self.path)
                here, there = SuccessorPredictor.load(self.path), SuccessorPredictor.load(self.path, device=device)
                for start in (True, False, False, True):
                    options: dict[str, Any] = dict(block=3, eta=0.05, optimizer=optimizer, start=start)
                    self.assertAlmostEqual(there.train_blocks(SEEN, ACTIONS, AFTER, **options),
                                           here.train_blocks(SEEN, ACTIONS, AFTER, **options), places=5)
                for found, wanted in zip(there.encode(SEEN).tolist(), here.encode(SEEN).tolist()):
                    for row, expected in zip(found, wanted):
                        for value, other in zip(row, expected):
                            self.assertAlmostEqual(value, other, places=5)
                replay = there.keep_replay([[(0.1,), (0.2,)]] * 2, [(0, 1)] * 2, [[(0.3,), (0.1,)]] * 2)
                found, = there.train_replay(replay, [(0, 1)], eta=0.05, optimizer=optimizer)  # type: ignore[arg-type]  # one of the two
                wanted = here.train_blocks([[(0.1,)] * 2, [(0.2,)] * 2], [(0, 0), (1, 1)], [[(0.3,)] * 2, [(0.1,)] * 2],
                                           **{**options, "block": 2, "start": True})
                self.assertAlmostEqual(found, wanted, places=5)
                self.assertAlmostEqual(there.train_blocks(SEEN, ACTIONS, AFTER, **options),
                                       here.train_blocks(SEEN, ACTIONS, AFTER, **options), places=5)
                there.save(self.path)
                self.assertEqual(_kept(self.path), kept)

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
