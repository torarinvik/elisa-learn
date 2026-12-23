"""Fits of networks that train by a method of their own. The library decides everything about the passes and asks for the rest."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_double, c_int32, c_uint32, c_uint64, c_void_p, memmove, string_at
from dataclasses import dataclass
from itertools import chain
from typing import TYPE_CHECKING, Any, Final

from .._layers import _shuffle_words
from .._library_binding import explained
from .._library_calls import lend, quick, whole
from ._dense_network import _DIVERGED, WIDE_SEED, NetworkError, Plan
from ._observed_fit import BEGINS, FINISHED, ONWARD, FitArrays

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Sequence
    from ctypes import _Pointer

    from typing_extensions import Unpack

    from .._history import FitHistory
    from .._types import FilePath, FitPlan, Floats
    from ._between_passes import BetweenPasses

_ZERO: Final = array("d", (0.0,))
# What the library asks for, besides what it asks between the passes of any fit.
_LEARNS, _EXAMINES, _KEEPS, _RESTORES = 8, 16, 32, 64


class _Question(Structure):
    """`ElisaLearnFitQuestion`."""

    _fields_ = [("context", c_void_p), ("pass_number", c_uint64), ("inputs", c_void_p), ("targets", c_void_p), ("steps", c_uint64),
                ("rate", c_double), ("numbers", POINTER(c_double)), ("count", c_uint64), ("stage", c_uint32)]


_ANSWER: Final = CFUNCTYPE(c_int32, POINTER(_Question))


class _Learner(Structure):
    """`ElisaLearnFitLearner`."""

    _fields_ = [("context", c_void_p), ("answer", _ANSWER),
                *((name, c_uint64) for name in ("networks", "everyone", "input_width", "target_width")), ("resumed", c_uint32)]


@dataclass
class LearnerFit:
    """What a fit asks of the networks. `shape` is how many of them the frames are for, or None for one network alone,
    and then the batch, the inputs and the outputs. `everyone` answer with a loss.

    `train(inputs, targets, rate)` takes frames as buffers of (networks, steps, batch, width), without the first for one
    network alone, and answers everyone's losses, as `examine()` does for what the fit holds out.
    """

    shape: tuple[int | None, int, int, int]
    everyone: int
    # The rate of every pass where there is no schedule.
    rate: float
    train: Callable[[memoryview[float], memoryview[float], float], Sequence[float]]
    examine: Callable[[], Sequence[float]] | None
    # Start from rest, before each pass, or None to go on.
    rest: Callable[[], object] | None
    # A checkpoint of the networks, and going back to one.
    kept: Callable[[], Any]
    restore: Callable[[Any], object]
    save: Callable[[FilePath], object]
    between: BetweenPasses
    # The networks after the best pass so far.
    best: Any = None

    def run(self, inputs: Floats, targets: Floats, history: FitHistory[Any], epochs: int,
            **plan: Unpack[FitPlan]) -> None:
        """Take the passes that `history` does not have yet, and add them to it."""
        networks, batch, width, outputs = self.shape
        arrays = FitArrays(self.everyone, self._room(history, epochs), self._room(history.validation, epochs * (self.examine is not None)),
                           self._room(history.scores, epochs * (self.between.score is not None)),
                           array("d", history.seconds) + _ZERO * (epochs - len(history)), array("Q"), array("f"))
        arrays.passes[:] = len(history), 0 if history.best_epoch is None else history.best_epoch + 1
        self.between.follow(self, arrays)
        errors: list[BaseException] = []
        answers = self._answers(errors)
        next(answers)
        learner = _Learner(None, _ANSWER(answers.send), networks or 1, self.everyone, batch * width, batch * outputs, True)
        seed = abs(plan["seed"])
        course = Plan(plan["min_delta"], plan["chunk_steps"], plan["repeat"], plan["hold"], seed % WIDE_SEED, plan["patience"],
                      plan["shuffle"], plan["reset_each_epoch"], plan["restore_best"], plan["seed"] < 0)
        rates = array("d", [self.rate]) * epochs
        given = (byref(learner), byref(course), *lend(_shuffle_words(seed // WIDE_SEED)), *lend(rates),
                 *lend(memoryview(inputs)), *lend(memoryview(targets)), *lend(arrays.losses), *lend(arrays.validation),
                 *lend(arrays.scores), *lend(arrays.seconds), arrays.passes, whole(2))
        status = quick("learner_fit")(*given)
        if errors:
            raise errors[0]
        taken, best = arrays.passes
        history[:], history.validation[:], history.scores[:] = (
            self.entries(values[:taken * self.everyone], self.everyone) for values in (arrays.losses, arrays.validation, arrays.scores))
        history.seconds[:], history.best_epoch = arrays.seconds[:taken], best - 1 if best else None
        if status == _DIVERGED:
            article = "the" if networks is None else "a"
            raise FloatingPointError(f"{article} loss became {history[-1]} at epoch {taken - 1}; lower eta")
        if status:
            raise NetworkError(status, explained(status))

    def _room(self, entries: Sequence[Any], epochs: int) -> array[float]:
        """Every pass's losses or scores one after another, with room for those that are not there yet."""
        known = array("d", entries if self.shape[0] is None else chain.from_iterable(entries))
        return known + _ZERO * (epochs * self.everyone - len(known))

    def entries(self, values: array[float], everyone: int) -> Sequence[Any]:
        """The losses of successive passes: a number each for one network, or a tuple of everyone's."""
        return values if self.shape[0] is None else list(zip(*[iter(values)] * everyone))

    # Between the passes nothing has to be brought up to date, and a network may become what it likes.
    def give_back(self) -> None: ...

    def lend(self) -> None: ...

    def kept_structure(self) -> bool:
        return True

    def _answers(self, errors: list[BaseException]) -> Generator[int, _Pointer[_Question], None]:
        """Answer each question that is sent. What an answer raises gives the fit up and is kept in `errors`.

        The library would lose an exception of a function that it calls. A generator goes on within its `try`, so that a signal
        such as Ctrl-C, which Python handles as soon as it runs again, ends up there too.
        """
        answer = 0
        while not errors:
            try:
                asked = (yield answer).contents
                answer = 1 + self._answer(asked)
            except GeneratorExit:
                return
            except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
                errors.append(error)
        yield 0

    def _answer(self, asked: _Question) -> int:
        stage, numbers, between = asked.stage, asked.numbers, self.between
        if stage == _LEARNS:
            _, _, width, outputs = self.shape
            _write(numbers, asked.count, self.train(self._frames(asked.inputs, asked.steps, width),
                                                    self._frames(asked.targets, asked.steps, outputs), asked.rate))
        elif stage == _EXAMINES:
            assert self.examine is not None  # the fit holds something out
            _write(numbers, asked.count, self.examine())
        elif stage == _KEEPS:
            self.best = self.kept()
        elif stage == _RESTORES:
            self.restore(self.best)
        elif stage == BEGINS:
            if between.schedule is not None:
                numbers[0] = between.schedule(asked.pass_number)
            if self.rest is not None:
                self.rest()
        else:
            if stage == FINISHED and between.checkpoint is not None and (numbers[0] or not (self.examine or between.score)):
                self.save(between.checkpoint)
            return between.watched(asked.pass_number, stage, numbers)
        return ONWARD

    def _frames(self, place: int, steps: int, width: int) -> memoryview[float]:
        """A copy of frames of the library's, which are gone after the call."""
        networks, batch, _, _ = self.shape
        shape = (steps, batch, width) if networks is None else (networks, steps, batch, width)
        return memoryview(string_at(place, 4 * (networks or 1) * steps * batch * width)).cast("f", shape)


def _write(room: _Pointer[c_double], count: int, losses: Sequence[float]) -> None:
    memmove(room, (c_double * count)(*losses), 8 * count)
