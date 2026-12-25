"""What the library is told of a mixture's lessons, and lessons from many examples in one call."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_float, c_uint32, c_uint64
from operator import index
from typing import TYPE_CHECKING, Any, Final

from .._history import _min_delta, _patience
from .._library_binding import Cancellation, flag
from .._library_calls import lend, quick, sizing
from ..networks._native_fit import _interruptible
from ..networks._resident import finished
from ..networks._rollout_learner import _seen

if TYPE_CHECKING:
    from typing_extensions import Buffer

    from ..objectives._objective import Objective

# The status of a call that a loss which is not a number ended.
_UNDECIDED: Final = 12


class Rule(Structure):
    """`ElisaLearnMixtureRule`."""

    _fields_ = [("price", c_double), ("entropy", c_double), ("seed", c_uint32), ("reserved", c_uint32)]


class Step(Structure):
    """`ElisaLearnMixtureStep`."""

    _fields_ = [*((name, c_double) for name in ("eta", "weight_decay", "momentum", "second_decay", "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved"))]


class Practice(Structure):
    """`ElisaLearnMixturePractice`."""

    _fields_ = [("seed", c_uint64), ("patience", c_uint64), ("margin", c_double), ("aim", c_uint32),
                *((name, c_float) for name in ("weight", "floor", "even")),
                *((name, c_uint32) for name in ("parts", "any_right", "shuffled", "exploring"))]


class ContestRule(Structure):
    """`ElisaLearnMixtureContest`."""

    _fields_ = [("seed", c_uint64), ("shuffled", c_uint32), ("reserved", c_uint32)]


class SpecialistRule(Structure):
    """`ElisaLearnSpecialistRule`."""

    _fields_: Final = [*((name, c_double) for name in ("good", "gain", "idle")),
                       *((name, c_uint64) for name in ("most", "settle", "least"))]


def _ended(status: int) -> None:
    """Raise what kept a call that goes through many examples from its end."""
    if status == _UNDECIDED:
        raise FloatingPointError("a loss became no number; lower eta, or look for numbers that are missing")
    finished(status)


def practise(mixture: tuple[Any, ...], inputs: Buffer, targets: Buffer, objective: Objective, step: Step, *, epochs: int,
             explore: bool, shuffled: bool, seed: int, patience: int | None, min_delta: float) -> array[float]:
    """Teach the mixture in these arrays many examples in one call, and return each epoch's mean loss."""
    goal, epochs = objective._goal(), index(epochs)
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    practice = Practice(seed, _patience(patience) or 0, _min_delta(min_delta), goal["aim"], goal["weight"], goal["floor"],
                        goal["even"], goal["parts"], goal["any_right"], shuffled, explore)
    losses, completed = array("d", bytes(8 * epochs)), array("Q", (0,))
    given = *_seen(goal["precision"]), *_seen(inputs), *_seen(targets), *lend(losses), *lend(completed)

    def taken(cancelled: Cancellation | None) -> int:
        return quick("mixture_practise")(*mixture, byref(step), byref(practice), *given, flag(cancelled))

    _ended(_interruptible(taken, None))
    return losses[:completed[0]]


class Contest:
    """Many examples that experts compete for, and how far they have come."""

    def __init__(self, inputs: Buffer, targets: Buffer, examples: int, epochs: int, *, shuffled: bool, seed: int) -> None:
        epochs = index(epochs)
        if min(epochs, examples) < 1:
            raise ValueError("epochs must be at least 1, and inputs hold an example")
        self._rule = ContestRule(seed, shuffled)
        self._given = *_seen(inputs), *_seen(targets)
        self.losses, self._advice = array("d", bytes(8 * epochs)), array("I", (0, 0))
        self._progress = *lend(array("I", bytes(4 * examples))), *lend(array("Q", (0, 0)))

    def go_on(self, mixture: tuple[Any, ...], step: Step, specialists: array[float]) -> tuple[int, int]:
        """Compete until the experts should change, and return how, and whom. (0, 0) says that all epochs are over."""

        def taken(cancelled: Cancellation | None) -> int:
            return quick("mixture_contend")(*mixture, byref(step), byref(self._rule), *lend(specialists), *self._given,
                                            *self._progress, *lend(self.losses), *lend(self._advice), flag(cancelled))

        _ended(_interruptible(taken, None))
        return self._advice[0], self._advice[1]


def copy_seed(specialists: array[float], seed: int) -> int:
    """What the library draws a copy of an expert from, by what it knows of the experts now."""
    return sizing("specialists_draw")(*lend(specialists), c_uint64(seed))
