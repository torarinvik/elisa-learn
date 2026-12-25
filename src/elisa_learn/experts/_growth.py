"""Experts that specialise, and are made where they are needed."""

from __future__ import annotations

from array import array
from contextlib import contextmanager
from ctypes import byref, c_uint64
from typing import TYPE_CHECKING, Any, SupportsIndex

from .._arguments import _finite_fp32
from .._callers import Closed, ShownList, Uncopied, refuse_own
from .._credit._buffers import flat
from .._library_calls import lend, quick
from ..networks._competing_mixture import Contest, SpecialistRule, copy_seed
from ..networks._resident import finished
from ._network import _CALLED, _EXPERTS, _KEPT, ExpertNetwork

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    from .._types import Numbers

# How many numbers the library keeps before those of each expert.
_FIXED = 20
_REMOVE, _SPLIT = 2, 3


class SpecialisingExperts(Uncopied, Closed):
    """Teach an ExpertNetwork by letting its experts compete for each row, and give it more where it needs them.

    `candidates` experts answer each row, all of them unless given. Each
    gets a share of the row by how little it misses and how highly it was
    scored, learns from the row by that much, and the router learns the
    shares. So experts come to differ, and the router to know who is best.

    Once the error has stopped falling above `good`, the expert that misses
    most is split in two, as long as there are fewer than `most`. If that
    has not lowered the error by `gain` of it when it stops falling again,
    the copy is taken out, and the next is tried. Experts that get less
    than `idle` of the rows are taken out too, down to `least` of them, which
    is as many as answer a row unless given. After at least `settle`
    lessons the error is looked at again, and after twice as many each time
    something had to be taken out, until the error rises by half. most=0
    only lets the experts there are compete.
    """

    _own_copy = "one made over another ExpertNetwork"

    experts: ExpertNetwork

    def __init__(self, experts: ExpertNetwork, *, candidates: int | None = None, least: int | None = None, good: float = 0.0,
                 most: int = 8, gain: float = 0.05, idle: float = 0.005, settle: int = 400, nudge: float = 0.3, seed: int = 0) -> None:
        refuse_own(experts, ExpertNetwork, _CALLED, "the experts compete in one call of the library's")
        experts._find()
        if experts._span > 1:
            raise ValueError("an ExpertNetwork cannot compete as one of the experts")
        if candidates is not None and candidates < 1 or settle < 1:
            raise ValueError("candidates and settle must be at least one")
        least = experts._keep if least is None else least
        if least < experts._keep:
            raise ValueError("least must be no fewer than the experts that answer a row")
        self.experts = experts
        self._candidates, self._nudge, self._seed = candidates, nudge, seed
        # Everything that says when to change the experts, which the library follows.
        count = len(experts)
        self._state = array("d", bytes(8 * (_FIXED + 2 * max(count, most))))
        finished(quick("specialists_begin")(*lend(self._state), c_uint64(count),
                                            byref(SpecialistRule(good, gain, idle, max(most, 0), settle, least))))

    def _followed(self, name: str) -> memoryview[Any]:
        """Each expert's share or error, among what the library follows."""
        values = memoryview(self._state)[_FIXED:]
        first = 0 if name == "shares" else len(values) // 2
        return values[first:first + len(self.experts)]

    @property
    def shares(self) -> list[float]:
        """The recent share of the rows won by each expert."""
        return ShownList(self._followed("shares"), "assign a whole list to shares")

    @shares.setter
    def shares(self, values: Iterable[float]) -> None:
        self._followed("shares")[:] = array("d", values)

    @property
    def errors(self) -> list[float]:
        """Each expert's contribution to the recent error."""
        return ShownList(self._followed("errors"), "assign a whole list to errors")

    @errors.setter
    def errors(self, values: Iterable[float]) -> None:
        self._followed("errors")[:] = array("d", values)

    @contextmanager
    def _competing(self, rows: int) -> Iterator[None]:
        """Let as many experts answer so many rows as compete for each, and afterwards as many as before."""
        experts, state = self.experts, self.experts._state()
        count, keep = int(state[_EXPERTS]), int(state[_KEPT])
        experts._arrange(rows, min(self._candidates or count, count))
        try:
            yield
        finally:
            experts._arrange(rows, keep)

    def fit(self, inputs: Numbers, targets: Numbers, *, eta: float, epochs: int = 1, batch: SupportsIndex = 32,
            shuffled: bool = True, seed: int = 0) -> array[float]:
        """Learn from many examples in native calls, and return each epoch's mean loss.

        It is what learn() does with `batch` of the rows at a time. The last
        batch of an epoch is filled up from the epoch's first examples. A call
        ends where the experts change. Every epoch takes the examples in a new
        order unless shuffled is false. Ctrl-C ends it between two batches.
        """
        experts = self.experts
        seen, wanted, examples, rows = experts._examples(inputs, targets, batch)
        contest = Contest(seen, wanted, examples, epochs, shuffled=shuffled, seed=seed)
        pace = _finite_fp32(eta, "eta")
        experts._check_settled()
        advice = _SPLIT
        while advice:
            with self._competing(rows):
                experts._step.eta = pace
                advice, expert = contest.go_on(experts, experts._step, self._state)
            self._heed(advice, expert)
        return contest.losses

    def learn(self, eta: float, inputs: Numbers, targets: Numbers) -> float:
        """Learn from rows of inputs and of targets, flat, and return the mean of half the squared errors.

        That is the error of answers drawn as the router scores the experts.
        """
        experts, seen, asked = self.experts, flat(inputs, "inputs"), flat(targets, "targets")
        rows, left = divmod(len(seen), experts._inputs)
        if left or not rows:
            raise ValueError("inputs must be whole rows")
        if len(asked) != rows * experts._outputs:
            raise ValueError("targets must be one row for each row of inputs")
        pace = _finite_fp32(eta, "eta")
        experts._check_settled()
        loss, advice = array("d", (0.0,)), array("I", (0, 0))
        with self._competing(rows):
            step = experts._step
            step.eta = pace
            finished(quick("mixture_compete")(*experts._mixture, byref(step), *lend(self._state), *lend(seen), *lend(asked),
                                              *lend(loss), *lend(advice)))
        self._heed(*advice)
        return loss[0]

    def _heed(self, advice: int, expert: int) -> None:
        """Change the experts as the library advises."""
        if advice == _REMOVE:
            self.experts.remove(expert)
        elif advice == _SPLIT:
            self.experts.split(expert, nudge=self._nudge, seed=copy_seed(self._state, self._seed))
        if advice:
            finished(quick("specialists_restart")(*lend(self._state), c_uint64(len(self.experts))))
