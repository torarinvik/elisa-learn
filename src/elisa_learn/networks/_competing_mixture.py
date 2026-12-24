"""Mixtures whose experts compete, and which get more of them where they need them, in Elisa Learn's C library."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint64
from operator import index
from typing import TYPE_CHECKING, Final

from .._library_binding import Cancellation, flag
from .._library_calls import lend, quick, sizing
from ._dense_network import DenseNetwork
from ._mixture_learner import ContestRule, MixtureCalls, MixtureLearner, _checked, _finished
from ._native_fit import _interruptible
from ._rollout_learner import _seen

if TYPE_CHECKING:
    from collections.abc import Sequence

    from typing_extensions import Buffer, Unpack

    from .._types import LessonRule
    from ._mixture_learner import Step

# What the library advises after a lesson, besides nothing and keeping the experts there are.
_REMOVE, _SPLIT = 2, 3


class SpecialistRule(Structure):
    """`ElisaLearnSpecialistRule`."""

    _fields_: Final = [*((name, c_double) for name in ("good", "gain", "idle")),
                       *((name, c_uint64) for name in ("most", "settle", "least"))]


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

    def go_on(self, mixture: MixtureCalls, step: Step, specialists: array[float]) -> tuple[int, int]:
        """Compete until the experts should change, and return how, and whom. (0, 0) says that all epochs are over."""

        def taken(cancelled: Cancellation | None) -> int:
            return quick("mixture_contend")(*mixture._mixture, byref(step), byref(self._rule), *lend(specialists), *self._given,
                                            *self._progress, *lend(self.losses), *lend(self._advice), flag(cancelled))

        _finished(_interruptible(taken, None))
        return self._advice[0], self._advice[1]


def copy_seed(specialists: array[float], seed: int) -> int:
    """What the library draws a copy of an expert from, by what it knows of the experts now."""
    return sizing("specialists_draw")(*lend(specialists), c_uint64(seed))


class CompetingMixture:
    """Teach a mixture by letting its experts compete for each row, and give it more where it needs them.

    The settings mean what they do in `SpecialisingExperts`, which does the
    same for an `ExpertNetwork`, and the results are the same. `candidates`
    experts answer each row, all of them unless given, and `least` have to stay.
    `mixture` is replaced by another when the experts change. To answer with
    fewer experts than compete, make another `MixtureLearner` over its networks.
    """
    mixture: MixtureLearner

    def __init__(self, mixture: MixtureLearner, *, candidates: int | None = None, least: int = 1, good: float = 0.0,
                 most: int = 8, gain: float = 0.05, idle: float = 0.005, settle: int = 400, nudge: float = 0.3, seed: int = 0) -> None:
        if min(least, most, settle, seed) < 0:
            raise ValueError("least, most, settle and seed are not negative")
        experts = len(mixture.experts)
        if mixture.keep != (experts if candidates is None else min(candidates, experts)):
            raise ValueError("the mixture's keep must be how many experts compete for a row")
        self.mixture, self._candidates, self._nudge, self._seed = mixture, candidates, nudge, seed
        self._specialists = array("d", bytes(8 * sizing("specialists_cells")(c_uint64(max(experts, most)))))
        _checked(quick("specialists_begin")(*lend(self._specialists), c_uint64(experts),
                                            byref(SpecialistRule(good, gain, idle, most, settle, least))))

    def learn(self, eta: float, inputs: Buffer, targets: Buffer, **settings: Unpack[LessonRule]) -> float:
        """Learn from rows of inputs and of targets, and return the mean of half the squared errors before the lesson.

        The settings are those of `MixtureLearner.learn`.
        """
        loss, advice, mixture = array("d", [0.0]), array("I", [0, 0]), self.mixture
        _checked(quick("mixture_compete")(*mixture._mixture, byref(mixture._step(eta, **settings)),
                                          *lend(self._specialists), *_seen(inputs), *_seen(targets), *lend(loss),
                                          *lend(advice)))
        self._follow(*advice)
        return loss[0]

    def fit(self, inputs: Buffer, targets: Buffer, *, eta: float, epochs: int = 1, shuffled: bool = True, seed: int = 0,
            **settings: Unpack[LessonRule]) -> array[float]:
        """Learn from many examples in native calls, and return each epoch's mean loss.

        It is what learn() does for each batch of rows in turn. The last batch
        of an epoch is filled up from the epoch's first examples. A call ends
        where the experts change. Every epoch takes the examples in an order
        that seed draws, unless shuffled is false. Ctrl-C ends it between two
        batches. The other settings are those of `MixtureLearner.learn`.
        """
        seen, width = memoryview(inputs), self.mixture.router.widths[0]
        contest = Contest(inputs, targets, seen.nbytes // seen.itemsize // width, epochs, shuffled=shuffled, seed=seed)
        while True:
            advice, expert = contest.go_on(self.mixture, self.mixture._step(eta, **settings), self._specialists)
            if not advice:
                return contest.losses
            self._follow(advice, expert)

    def _follow(self, advice: int, expert: int) -> None:
        members = list(range(len(self.mixture.experts)))
        if advice == _REMOVE:
            del members[expert]
        elif advice == _SPLIT:
            members.append(expert)
        if advice in (_REMOVE, _SPLIT):
            self.mixture = self._regrouped(members)
        if advice:
            _checked(quick("specialists_restart")(*lend(self._specialists), c_uint64(len(members))))

    def _regrouped(self, members: Sequence[int]) -> MixtureLearner:
        """A mixture of the experts with these numbers, where one that is there again is a new copy."""
        old = self.mixture
        router, experts, moments = old.router, old.experts, old.router._counts[4]
        plain = [()] * len(router.activations)
        new = MixtureLearner(
            DenseNetwork._described(1, router.batch, (*router.widths[:-1], len(members)), router.activations, plain, moments),
            experts._like(members, moments), keep=min(self._candidates or len(members), len(members)), threads=old._threads)
        _checked(quick("mixture_regroup")(*old._mixture, *new._mixture, c_uint64(new.keep), *lend(array("I", members)),
                                          c_double(self._nudge), c_uint64(copy_seed(self._specialists, self._seed))))
        return new
