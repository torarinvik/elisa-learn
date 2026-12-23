"""Experts that specialise, and are made where they are needed."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, SupportsIndex

from .._credit import RowTrainer
from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend
from ..networks._competing_mixture import Contest
from ._fit import Loan, rows_of

if TYPE_CHECKING:
    from .._types import LentRecord, Numbers
    from ._network import ExpertNetwork

# Where the library keeps how far apart misses are, and how many numbers come before each expert's.
_SPREAD, _FIXED = 6, 20
_REMOVE, _SPLIT = 2, 3


class SpecialisingExperts:
    """Teach an ExpertNetwork by letting its experts compete for each row, and give it more where it needs them.

    `candidates` experts answer each row, all of them unless given. Each
    gets a share of the row by how little it misses and how highly it was
    scored, learns from the row by that much, and the router learns the
    shares. So experts come to differ, and the router to know who is best.

    Once the error has stopped falling above `good`, the expert that misses
    most is split in two, as long as there are fewer than `most`. If that
    has not lowered the error by `gain` of it when it stops falling again,
    the copy is taken out, and the next is tried. Experts that get less
    than `idle` of the rows are taken out too. After at least `settle`
    lessons the error is looked at again, and after twice as many each time
    something had to be taken out, until the error rises by half. most=0
    only lets the experts there are compete.
    """

    def __init__(self, experts: ExpertNetwork, *, candidates: int | None = None, good: float = 0.0, most: int = 8,
                 gain: float = 0.05, idle: float = 0.005, settle: int = 400, nudge: float = 0.3, seed: int = 0) -> None:
        if not all(isinstance(expert, RowTrainer) for expert in experts.experts):
            raise ValueError("an ExpertNetwork cannot compete as one of the experts")
        if candidates is not None and candidates < 1 or settle < 1:
            raise ValueError("candidates and settle must be at least one")
        self.experts = experts
        self._candidates, self._nudge, self._seed = candidates, nudge, seed
        # Everything that says when to change the experts, which the library follows.
        count = len(experts.experts)
        self._state = array("d", bytes(8 * (_FIXED + 2 * count)))
        if not _cpu_backend().begin_specialists(self._state, count, good, gain, idle, most, settle, experts._choice["kept"]):
            raise ValueError("good, gain and idle must be numbers")
        self._start_over()

    def _start_over(self) -> None:
        count = len(self.experts.experts)
        state = self._state[:_FIXED] + array("d", bytes(16 * count))
        _cpu_backend().restart_specialists(state, count)
        self._state = state
        self._takings: LentRecord = {"rows": zeros(count), "misses": zeros(count)}
        # The lists of shares and errors, once a caller has asked for them.
        self._exposed: dict[str, list[float]] = {}

    def _held(self, name: str) -> memoryview[float]:
        """Each expert's share or error, among what the library follows."""
        values: memoryview[float] = memoryview(self._state)[_FIXED:]  # type: ignore[assignment]  # its numbers are FP64
        half = len(values) // 2
        return values[:half] if name == "shares" else values[half:]

    def _values(self, name: str) -> list[float]:
        if name not in self._exposed:
            self._exposed[name] = list(self._held(name))
        return self._exposed[name]

    @property
    def shares(self) -> list[float]:
        """The recent share of the rows won by each expert."""
        return self._values("shares")

    @shares.setter
    def shares(self, values: list[float]) -> None:
        self._exposed["shares"] = values

    @property
    def errors(self) -> list[float]:
        """Each expert's contribution to the recent error."""
        return self._values("errors")

    @errors.setter
    def errors(self, values: list[float]) -> None:
        self._exposed["errors"] = values

    def _read_exposed(self) -> None:
        """Take in what a caller may have written to the lists of shares and errors."""
        for name, values in self._exposed.items():
            if len(values) != len(self.experts.experts):
                raise ValueError("expected one share and error per expert")
            self._held(name)[:] = array("d", values)

    def fit(self, inputs: Numbers, targets: Numbers, *, eta: float, epochs: int = 1, batch: SupportsIndex = 32,
            shuffled: bool = True, seed: int = 0) -> array[float]:
        """Learn from many examples in native calls, and return each epoch's mean loss.

        It is what learn() does with `batch` of the rows at a time. The last
        batch of an epoch is filled up from the epoch's first examples. A call
        ends where the experts change. Every epoch takes the examples in a new
        order unless shuffled is false. Ctrl-C ends it between two batches.
        """
        experts = self.experts
        seen, examples, rows = rows_of(experts, inputs, batch)
        contest = Contest(seen, flat(targets, "targets"), examples, epochs, shuffled=shuffled, seed=seed)
        while True:
            count = len(experts.experts)
            self._read_exposed()
            with Loan(experts, rows, eta, competing=min(self._candidates or count, count)) as loan:
                try:
                    advice, expert = contest.go_on(loan.mixture, loan.step, self._state)
                finally:
                    self._show_exposed()
            self._heed(advice, expert)
            if not advice:
                return contest.losses

    def learn(self, eta: float, inputs: Numbers, targets: Numbers) -> float:
        """Learn from rows of inputs and of targets, flat, and return the mean of half the squared errors.

        That is the error of answers drawn as the router scores the experts.
        """
        experts, backend = self.experts, _cpu_backend()
        wanted = flat(targets, "targets")
        choice, count = experts._choice, len(experts.experts)
        self._read_exposed()
        kept = choice["kept"]
        choice["kept"] = candidates = min(self._candidates or count, count)
        try:
            experts.rows(inputs, explore=candidates < count)
            rows = len(experts.signals) // experts._outputs
            misses = experts._kept.take("misses", rows * candidates)
            error = backend.compete(choice, experts._own_answers, wanted, experts._own_signals,
                                    experts.router.signals, misses, self._takings, self._state[_SPREAD])
            if error < 0.0:
                raise ValueError("targets must be one row for each row of inputs")
        finally:
            choice["kept"] = kept
            experts._forward_valid = False
        experts._over = rows
        experts._teach_experts()
        experts._teach_router()
        experts.step(eta)
        self._follow(rows, error)
        return error

    def _follow(self, rows: int, error: float) -> None:
        """Take in how a lesson went, and change the experts where that calls for it."""
        experts = self.experts
        change = _cpu_backend().follow_specialists(self._state, self._takings, rows, experts._outputs, error)
        if change is None:
            raise ValueError("expected one share and error per expert")
        self._show_exposed()
        self._heed(change["advice"], change["expert"])

    def _show_exposed(self) -> None:
        for name, values in self._exposed.items():
            values[:] = self._held(name).tolist()

    def _heed(self, advice: int, expert: int) -> None:
        """Change the experts as the library advises."""
        if advice == _REMOVE:
            self.experts.remove(expert)
        elif advice == _SPLIT:
            self._seed += 1
            self.experts.split(expert, nudge=self._nudge, seed=self._seed)
        if advice:
            self._start_over()
