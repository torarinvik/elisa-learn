"""The library's world models and plans against the ones Python trains. Run it with `make test-library`."""

from __future__ import annotations

import unittest
from array import array
from ctypes import Structure, byref, c_double, c_int32, c_size_t, c_uint32, c_uint64
from random import Random
from typing import TYPE_CHECKING, Any

from elisa_learn._library_binding import library
from elisa_learn.networks._native_fit import dense_network_of
from elisa_learn.models import BeliefPlanner, WorldModel
from tests.interface.test_predictions import borrowed

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

FEATURES, BATCH, STEPS, WIDTH = 2, 3, 4, 3
# Which of the model's doubles counts its lessons.
LEARNED = 8


class Shape(Structure):
    """`ElisaLearnWorldShape`."""

    _fields_ = [(name, c_uint64) for name in ("features", "state", "actions", "parts", "seed")] + [
        (name, c_double) for name in ("floor", "withhold")] + [(name, c_uint32) for name in ("timed", "reserved")]


class Rule(Structure):
    """`ElisaLearnWorldRule`."""

    _fields_ = [(name, c_double) for name in (
        "dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum", "second_decay", "epsilon")] + [
        (name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved")]


class PlanRule(Structure):
    """`ElisaLearnPlanRule`."""

    _fields_ = [(name, c_uint64) for name in ("steps", "width", "candidates", "elite")] + [
        (name, c_uint32) for name in ("choosing", "reserved")]


RULE = Rule(dt=0.5, tau_m=1.0, tau_r=0.5, eta=0.01, momentum=0.9, second_decay=0.999, epsilon=1e-8, adam=1)


def called(name: str, *arguments: Any) -> None:
    """Call a function of the library, which has to succeed, and lend it every array."""
    call = getattr(library(), f"elisa_learn_{name}")
    call.restype = c_int32
    status = call(*(part for argument in arguments
                    for part in (borrowed(argument) if isinstance(argument, array) else (argument,))))
    if status:
        raise ValueError(status)


def doubles(count: int) -> array[float]:
    return array("d", bytes(8 * count))


class NativeWorld:
    """The arrays of a model that starts out as one of Python's."""

    def __init__(self, model: WorldModel) -> None:
        network = dense_network_of(model.network)
        shape = Shape(FEATURES, model.state, WIDTH, model._shape["parts"], 4, model.floor, model.withhold, model.timed)
        size = library().elisa_learn_world_memory
        size.restype = c_size_t
        self.arrays = network._counts, network._cells, doubles(size(*borrowed(network._counts), byref(shape)))
        called("world_begin", *self.arrays, byref(shape))
        self.arrays[2][LEARNED] = model._learned

    def call(self, name: str, *arguments: Any) -> None:
        called(f"world_{name}", *self.arrays, *arguments)

    def belief(self) -> tuple[tuple[float, ...], tuple[float, ...]]:
        found = doubles(FEATURES), doubles(FEATURES)
        self.call("belief", *found)
        return tuple(found[0]), tuple(found[1])


class WorldTest(unittest.TestCase):
    def setUp(self) -> None:
        self.draw = Random(5)

    def models(self) -> Iterator[tuple[WorldModel, NativeWorld]]:
        for discrete in (True, False):
            for futures, timed, hidden in ((1, True, (6,)), (3, False, (5, 4)), (1, False, ())):
                with self.subTest(discrete=discrete, futures=futures):
                    kind = {"actions": WIDTH} if discrete else {"action_width": WIDTH}
                    model = WorldModel(FEATURES, state=3, hidden=hidden, batch=BATCH, futures=futures, timed=timed, seed=4,
                                       dt=0.5, tau_m=1.0, tau_r=0.5, **kind)
                    # The network's moments are there once it has learned.
                    self.lesson(model)
                    yield model, NativeWorld(model)

    def seen(self, rows: int) -> array[float]:
        return array("f", (float("nan") if self.draw.random() < 0.2 else self.draw.gauss(0, 1)
                           for _ in range(rows * FEATURES)))

    def done(self, model: WorldModel, rows: int) -> tuple[Any, array[int], array[float]]:
        """What is done in some rows, as Python's model takes it and as the library does."""
        if model.actions.discrete:
            taken = [self.draw.randrange(WIDTH) for _ in range(rows)]
            return taken, array("I", (choice + 1 for choice in taken)), array("f")
        vectors = array("f", (self.draw.gauss(0, 1) for _ in range(rows * WIDTH)))
        return vectors, array("I"), vectors

    def lesson(self, model: WorldModel, native: NativeWorld | None = None) -> None:
        rows = BATCH * STEPS
        shown, (taken, choices, vectors) = self.seen(rows + BATCH), self.done(model, rows)
        lengths = [self.draw.choice((0.5, 1.0, 1.5)) for _ in range(STEPS)]
        rewards = array("f", (self.draw.gauss(0, 1) for _ in range(rows)))
        over = array("f", (float(self.draw.random() < 0.3) for _ in range(rows)))
        losses = model.learn(shown, taken, eta=0.01, rewards=rewards, ended=over, elapsed=lengths)
        if native is not None:
            found = doubles(3)
            native.call("learn", byref(RULE), shown, choices, vectors, array("d", lengths), rewards, over, found)
            expected = dense_network_of(model.network)
            self.assertEqual(native.arrays[0], expected._counts)
            self.agree(model, found, losses.values())
            self.agree(model, native.arrays[1], expected._cells)

    def agree(self, model: WorldModel, found: Iterable[float], expected: Iterable[Any]) -> None:
        """Bit for bit with one outcome. With several, the library and the module Python loads, which are compiled apart,
        fuse a product and a sum at different places, so that a last bit differs and what is learned from it."""
        found, expected = array("d", found), array("d", expected)
        if model._shape["parts"]:
            self.assertEqual(len(found), len(expected))
            self.assertLess(max(abs(own - other) for own, other in zip(found, expected)), 1e-4)
        else:
            self.assertEqual(found.tobytes(), expected.tobytes())

    def test_library_learns_and_follows_what_the_model_does(self) -> None:
        for model, native in self.models():
            for _ in range(4):
                self.lesson(model, native)
                self.follow(model, native)

    def follow(self, model: WorldModel, native: NativeWorld) -> None:
        held = doubles(1)
        for step in range(3):
            taken, choices, vectors = self.done(model, 1)
            length, observed = 1.0 if step else 0.5, self.seen(1)
            model.predict(taken[0] if model.actions.discrete else list(taken), dt=length)
            native.call("predict", byref(RULE), choices, vectors, c_double(length))
            self.believe(model, native)
            native.call("correct", observed, held)
            self.agree(model, held, (model.correct(list(observed)),))
            self.believe(model, native)

    def believe(self, model: WorldModel, native: NativeWorld) -> None:
        for found, expected in zip(native.belief(), model.belief()):
            self.agree(model, found, expected)

    def test_library_plans_what_the_planner_does(self) -> None:
        for model, native in self.models():
            self.follow(model, native)
            planner = BeliefPlanner([model], gamma=0.9, caution=0.1, seed=7)
            rule = PlanRule(3, WIDTH, 20, 3, model.actions.discrete)
            size = library().elisa_learn_plans_cells
            size.restype = c_size_t
            state, random, score = doubles(size(byref(rule))), doubles(627), doubles(1)
            called("plans_seed", random, c_uint64(7))
            for _ in range(2):
                plan = planner.plan(3, candidates=20, rounds=4)
                called("plans_begin", state, byref(rule))
                native.call("plan", byref(RULE), state, random, c_uint64(4), c_double(0.9), c_double(0.1))
                choices = array("I", bytes(4 * 3 if model.actions.discrete else 0))
                vectors = doubles(0 if model.actions.discrete else 3 * WIDTH)
                called("plans_best", state, choices, vectors, score)
                own = [choice - 1 for choice in choices] if model.actions.discrete else [
                    list(vectors[first:first + WIDTH]) for first in range(0, 3 * WIDTH, WIDTH)]
                self.assertEqual((own, score[0]), (plan.actions, plan.score))


if __name__ == "__main__":
    unittest.main()
