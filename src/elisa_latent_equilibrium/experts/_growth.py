"""Experts that specialise, and are made where they are needed."""

from __future__ import annotations

from array import array

from .._credit import RowTrainer
from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend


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

    # How far the error must rise before splitting is worth another try.
    _RISE = 1.5

    def __init__(self, experts, *, candidates=None, good=0.0, most=8, gain=0.05, idle=0.005, settle=400, nudge=0.3,
                 seed=0):
        if not all(isinstance(expert, RowTrainer) for expert in experts.experts):
            raise ValueError("an ExpertNetwork cannot compete as one of the experts")
        if candidates is not None and candidates < 1 or settle < 1:
            raise ValueError("candidates and settle must be at least one")
        self.experts = experts
        self._candidates, self._good, self._most = candidates, good, most
        self._gain, self._idle, self._settle, self._nudge, self._seed = gain, idle, settle, nudge, seed
        # The error before the latest split, while it is on trial, and the lowest one that stopped falling.
        self._trial, self._lowest = None, float("inf")
        # How many splits in a row were of no use, and how many times `settle` lessons to wait.
        self._vain, self._patience = 0, 1
        self._spread, self._lessons = 0.0, 0
        self._start_over()

    def _start_over(self):
        count = len(self.experts.experts)
        self._history = dict(shares=array("d", [1.0 / count]) * count, errors=array("d", [0.]) * count,
                             progress=array("d", [0.]) * 5)
        self._takings = dict(rows=zeros(count), misses=zeros(count))
        self._exposed = {}
        self._seen = 0

    def _values(self, name):
        # Keep a live list only once a caller asks for it.
        if name not in self._exposed:
            self._exposed[name] = list(self._history[name])
        return self._exposed[name]

    @property
    def shares(self):
        """The recent share of the rows won by each expert."""
        return self._values("shares")

    @shares.setter
    def shares(self, values):
        self._exposed["shares"] = values

    @property
    def errors(self):
        """Each expert's contribution to the recent error."""
        return self._values("errors")

    @errors.setter
    def errors(self, values):
        self._exposed["errors"] = values

    def learn(self, eta, inputs, targets):
        """Learn from rows of inputs and of targets, flat, and return the mean of half the squared errors.

        That is the error of answers drawn as the router scores the experts.
        """
        experts, backend = self.experts, _cpu_backend()
        targets = flat(targets, "targets")
        choice, count = experts._choice, len(experts.experts)
        if self._exposed:
            for name, values in self._exposed.items():
                if len(values) != count:
                    raise ValueError("expected one share and error per expert")
                buffer = self._history[name]
                for index, value in enumerate(values):
                    buffer[index] = value
        kept = choice["kept"]
        choice["kept"] = candidates = min(self._candidates or count, count)
        try:
            experts.rows(inputs, explore=candidates < count)
            rows = len(experts.signals) // experts._outputs
            misses = experts._kept.take("misses", rows * candidates)
            error = backend.compete(choice, experts._own_answers, targets, experts._own_signals,
                                    experts.router.signals, misses, self._takings, self._spread)
            if error < 0.0:
                raise ValueError("targets must be one row for each row of inputs")
        finally:
            choice["kept"] = kept
            experts._forward_valid = False
        experts._over = rows
        experts._teach_experts()
        experts._teach_router()
        experts.step(eta)
        self._follow(self._takings, rows, error)
        return error

    def _follow(self, takings, rows, error):
        """Take in how a lesson went, and change the experts where that calls for it."""
        self._seen += 1
        self._lessons += 1
        balance = _cpu_backend().follow_rivals(takings, self._history, rows, self.experts._outputs,
                                               self._seen, self._lessons, self._spread, error)
        if balance is None:
            raise ValueError("expected one share and error per expert")
        if self._exposed:
            for name, values in self._exposed.items():
                values[:] = self._history[name]
        self._spread = balance["spread"]
        if not self._most or self._seen < self._settle:
            return
        error = balance["error_mean"]
        if error > self._RISE * self._lowest:
            self._lowest, self._vain, self._patience = error, 0, 1
        if not balance["improving"] and balance["observations"] >= self._patience * self._settle:
            self._lowest = min(self._lowest, error)
            self._reconsider(error)
            self._start_over()

    def _reconsider(self, error):
        experts, count = self.experts, len(self.experts.experts)
        before, self._trial = self._trial, None
        idle = [place for place, share in enumerate(self._history["shares"]) if share < self._idle]
        if before is not None and error > (1.0 - self._gain) * before:
            self._take_out(count - 1)
            self._vain += 1
        elif idle and count > experts._choice["kept"]:
            self._take_out(idle[-1])
        elif error > self._good and count < self._most:
            ranked = sorted(range(count), key=self._history["errors"].__getitem__, reverse=True)
            self._vain = 0 if before is not None else self._vain
            self._trial, self._seed = error, self._seed + 1
            experts.split(ranked[self._vain % count], nudge=self._nudge, seed=self._seed)

    def _take_out(self, expert):
        self.experts.remove(expert)
        self._patience *= 2
