"""Networks of experts kept and taught by Elisa Learn's C library."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
)
from functools import lru_cache, partial
from operator import index
from typing import TYPE_CHECKING, Any, Final

from .. import _library_binding
from .._arguments import _thread_count
from .._callers import Closed
from .._library_binding import Cancellation, flag
from .._library_calls import choice, lend, quick
from .._history import _min_delta, _patience
from ._dense_network import DensePopulation, NetworkError
from ._dense_team import DenseTeam
from ._native_fit import _interruptible
from ._rollout_learner import _seen

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Buffer, Unpack

    from .._types import LessonRule
    from ..objectives._objective import Objective
    from ._dense_network import DenseNetwork

_COUNTS: Final = (POINTER(c_uint64), c_size_t)
_CELLS: Final = (POINTER(c_float), c_size_t)
_REALS: Final = (POINTER(c_double), c_size_t)
_MIXTURE: Final = (*_COUNTS, *_CELLS, *_COUNTS, *_CELLS, *_REALS, POINTER(c_uint32), c_size_t, *_CELLS)
# Where the state counts each expert's rows, and how many choices for each expert come before the rows' own.
_USAGE, _CHOSEN = 9, 7
# The status of a practice that a loss which is not a number ended.
_UNDECIDED: Final = 12
_NONE: Final = lend(array("f"))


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


# The parameters of each function, as elisa_learn_mixtures.h declares them. All of them answer a status.
SIGNATURES: Final = {
    "sizes": (*_COUNTS, *_COUNTS, c_uint64, *_COUNTS),
    "begin": (*_MIXTURE, c_uint64, POINTER(Rule), *_REALS),
    "wake": (*_MIXTURE, c_uint64, c_uint32),
    "answer": (*_MIXTURE, c_uint32, *_CELLS, c_uint32, *_CELLS),
    "learn": (*_MIXTURE, POINTER(Step), *_CELLS, *_CELLS),
    "practise": (*_MIXTURE, POINTER(Step), POINTER(Practice), *_CELLS, *_CELLS, *_CELLS, *_REALS, *_COUNTS,
                 POINTER(c_uint32)),
    "save": (*_MIXTURE, c_char_p),
    "load": (*_MIXTURE, c_char_p),
    "compete": (*_MIXTURE, POINTER(Step), *_REALS, *_CELLS, *_CELLS, *_REALS, POINTER(c_uint32), c_size_t),
    "contend": (*_MIXTURE, POINTER(Step), POINTER(ContestRule), *_REALS, *_CELLS, *_CELLS, POINTER(c_uint32), c_size_t,
                *_COUNTS, *_REALS, POINTER(c_uint32), c_size_t, POINTER(c_uint32)),
    "regroup": (*_MIXTURE, *_MIXTURE, c_uint64, POINTER(c_uint32), c_size_t, c_double, c_uint64),
}


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("mixture_", SIGNATURES, c_int32)


def _checked(status: int) -> None:
    if status:
        raise NetworkError(status, _library_binding.explained(status))


def _finished(status: int) -> None:
    """Whether a call that goes through many examples got to its end."""
    if status == _UNDECIDED:
        raise FloatingPointError("a loss became no number; lower eta, or look for numbers that are missing")
    _checked(status)


class MixtureCalls:
    """The calls that a mixture of `networks` and an `ExpertNetwork` have in common."""

    # The seven arrays of the mixture, as the library takes them.
    _mixture: tuple[Any, ...]

    def _practise(self, inputs: Buffer, targets: Buffer, objective: Objective, step: Step, *, epochs: int, explore: bool,
                  shuffled: bool, seed: int, patience: int | None, min_delta: float) -> array[float]:
        """Learn from many examples in one call, by a step that is ready for the library."""
        goal, epochs = objective._goal(), index(epochs)
        if epochs < 1:
            raise ValueError("epochs must be at least 1")
        practice = Practice(seed, _patience(patience) or 0, _min_delta(min_delta), goal["aim"], goal["weight"], goal["floor"],
                            goal["even"], goal["parts"], goal["any_right"], shuffled, explore)
        losses, completed = array("d", bytes(8 * epochs)), array("Q", (0,))
        given = *_seen(goal["precision"]), *_seen(inputs), *_seen(targets), *lend(losses), *lend(completed)

        def taken(cancelled: Cancellation | None) -> int:
            return quick("mixture_practise")(*self._mixture, byref(step), byref(practice), *given, flag(cancelled))

        _finished(_interruptible(taken, None))
        return losses[:completed[0]]


class MixtureLearner(Closed, MixtureCalls):
    """A router and the experts it sends each row of inputs to. Experts that are not chosen do not run.

    `router` is a `DenseNetwork` that scores every expert, and `experts` a
    `DensePopulation` of networks that each answer rows as the mixture does,
    or several `DenseNetwork`s where they differ in depth or width, which then
    live in the `DenseTeam` that `experts` becomes. The settings mean what
    they do in `ExpertNetwork`, which does the same for a `MultilayerGLE`
    each and for experts that are mixtures themselves, and the results are
    the same. A mixture answers as many rows at a time as the
    router's batch, and moves its networks once in each lesson. The networks
    keep what their optimizer needs.
    """
    router: DenseNetwork
    experts: DenseTeam | DensePopulation
    keep: int

    def __init__(self, router: DenseNetwork, experts: DensePopulation | DenseTeam | Iterable[DenseNetwork], *, keep: int = 1, price: float = 0.0,
                 costs: Sequence[float] | None = None, entropy: float = 0.0, seed: int = 0,
                 threads: int | None = None) -> None:
        if keep < 0 or not 0 <= seed < 2**32:
            raise ValueError("keep is not negative, and seed a nonnegative 32-bit integer")
        if not isinstance(experts, (DensePopulation, DenseTeam)):
            experts = DenseTeam(experts)
        self.router, self.experts, self.keep = router, experts, keep
        self._threads = _thread_count(threads)
        lengths = (c_uint64 * 3)()
        _checked(_functions()["sizes"](*router._lent_counts(), *experts._lent_counts(), keep, lengths, 3))
        self._state, self._choices = array("d", bytes(8 * lengths[0])), array("I", bytes(4 * lengths[1]))
        self._cells = array("f", bytes(4 * lengths[2]))
        self._answers = router.batch * experts._outputs
        # The networks and the mixture, lent to every call.
        self._mixture = tuple(part for values in (router._counts, router._cells, experts._counts, experts._cells,
                                                  self._state, self._choices, self._cells) for part in lend(values))
        given = array("d", () if costs is None else costs)
        _checked(quick("mixture_begin")(*self._mixture, c_uint64(keep), byref(Rule(price, entropy, seed)), *lend(given)))
        self._answer = partial(quick("mixture_answer"), *self._mixture, choice(self._threads))
        self._learn = partial(quick("mixture_learn"), *self._mixture)

    @property
    def usage(self) -> list[int]:
        """How many rows each expert has answered."""
        return [int(rows) for rows in self._state[_USAGE:_USAGE + len(self.experts)]]

    @property
    def chosen(self) -> list[list[int]]:
        """The experts that answered each of the latest rows, best first."""
        first, kept = _CHOSEN * len(self.experts) + 1, self.keep
        return [self._choices[place:place + kept].tolist() for place in range(first, first + self.router.batch * kept, kept)]

    def sleep(self, expert: int) -> None:
        """Keep the router from choosing an expert until it is woken."""
        self._wake(expert, 0)

    def wake(self, expert: int) -> None:
        self._wake(expert, 1)

    def _wake(self, expert: int, awake: int) -> None:
        place = range(len(self.experts))[expert]
        _checked(quick("mixture_wake")(*self._mixture, c_uint64(place), choice(awake)))

    def rows(self, inputs: Buffer, *, explore: bool = False) -> array[float]:
        """Answer a batch of rows of float32 inputs. With explore=True the router draws the experts, as rewards need."""
        answers = array("f", bytes(4 * self._answers))
        _checked(self._answer(*_seen(inputs), choice(bool(explore)), *lend(answers)))
        return answers

    def learn(self, eta: float, signals: Buffer, *, rewards: Buffer | None = None,
              **settings: Unpack[LessonRule]) -> None:
        """Learn from the signals at the latest answers and, if given, the rows' rewards.

        weight_decay, momentum, nesterov, second_decay and epsilon are optional, and mean what they do in
        `DenseNetwork.train`. `momentum` is 0.9 by default where the networks keep moments.
        """
        _checked(self._learn(byref(self._step(eta, **settings)), *_seen(signals),
                             *(_NONE if rewards is None else _seen(rewards))))

    def fit(self, inputs: Buffer, targets: Buffer, objective: Objective, *, eta: float, epochs: int = 1,
            explore: bool = False, shuffled: bool = True, seed: int = 0, patience: int | None = None,
            min_delta: float = 0.0, **settings: Unpack[LessonRule]) -> array[float]:
        """Learn from many examples in one native call, and return each epoch's mean loss.

        It is what rows(), objective.add() and learn() do for each batch of
        rows in turn. The last batch of an epoch is filled up from the
        epoch's first examples. objective compares each row's answer with its
        targets. With explore=True the router draws the experts, and each
        row's reward is minus its loss. Every epoch takes the examples in an
        order that seed draws, unless shuffled is false. Stop after
        `patience` epochs without improving the best loss by more than
        `min_delta`. Ctrl-C ends it between two batches. The other settings
        are those of learn().
        """
        return self._practise(inputs, targets, objective, self._step(eta, **settings), epochs=epochs, explore=explore,
                              shuffled=shuffled, seed=seed, patience=patience, min_delta=min_delta)

    def _step(self, eta: float, *, weight_decay: float = 0.0, momentum: float | None = None, nesterov: bool = False,
              second_decay: float = 0.999, epsilon: float = 1e-8) -> Step:
        """How the networks learn, for the library."""
        moments = self.router._counts[4]
        carried = (0.9 if moments else 0.0) if momentum is None else momentum
        return Step(eta, weight_decay, carried, second_decay, epsilon, nesterov, moments == 2, self._threads)

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with what the mixture remembers. Save its networks beside it."""
        _checked(quick("mixture_save")(*self._mixture, c_char_p(os.fsencode(path))))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from the mixture at `path`, over networks that have carried on from their own checkpoints."""
        before = self._state[:]
        status = quick("mixture_load")(*self._mixture, c_char_p(os.fsencode(path)))
        if status:
            self._state[:] = before
        _checked(status)
