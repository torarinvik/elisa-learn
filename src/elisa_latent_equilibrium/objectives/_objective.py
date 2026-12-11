"""The interface every objective follows."""

from __future__ import annotations

from math import isnan

from .._arguments import _finite_fp32
from .._credit._buffers import flat
from .._layers import _cpu_backend


class Block:
    """A block of rates as objectives see it, with the other buffers they compare it with."""

    def __init__(self, rates, inputs):
        view = memoryview(rates)
        if view.ndim == 2:
            self.steps, (self.batch, self.width) = 1, view.shape
        elif view.ndim == 3:
            self.steps, self.batch, self.width = view.shape
        else:
            raise ValueError("rates must have shape (steps, batch, width) or (batch, width)")
        self.rates = flat(view, "rates")
        self._inputs = inputs

    @property
    def rows(self):
        return self.steps * self.batch

    def input(self, name):
        try:
            return flat(self._inputs[name], name)
        except KeyError:
            raise ValueError(f"this objective needs {name}") from None

    def step(self, values, step, per_row):
        """One step's share of a flat buffer with `per_row` values for each row."""
        size = self.batch * per_row
        return memoryview(values)[step * size:(step + 1) * size]


class Objective:
    """Something for a network's rates to aim at. `weight` scales its signals; zero turns it off."""

    def __init__(self, weight: float = 1.0):
        self.weight = _finite_fp32(weight, "weight")

    def add(self, rates, signals, **inputs) -> float:
        """Add the objective's signals for `rates` to `signals` and return its loss, unweighted."""
        block = Block(rates, inputs)
        loss = self._add(_cpu_backend(), block, flat(signals, "signals"), self.weight)
        if isnan(loss):
            raise ValueError(f"{type(self).__name__} cannot read buffers of these sizes")
        return loss

    def _add(self, backend, block: Block, signals, weight: float) -> float:
        raise NotImplementedError

    def _goal(self):
        """What the native code needs to find the signals of many steps by itself."""
        raise TypeError(f"{type(self).__name__} does not compare each row's outputs with what they should have been")


class PairedObjective(Objective):
    """An objective that compares equal parts of each step's batch with one another."""

    parts = 2

    def _add(self, backend, block, signals, weight):
        if block.batch % self.parts:
            raise ValueError(f"{type(self).__name__} splits each step's batch into {self.parts} equal parts")
        rows = block.batch // self.parts
        size = rows * block.width
        total = 0.0
        for step in range(block.steps):
            rates, asked = (block.step(values, step, block.width) for values in (block.rates, signals))
            total += self._compare(backend, block, step, rows,
                                   [rates[part * size:(part + 1) * size] for part in range(self.parts)],
                                   [asked[part * size:(part + 1) * size] for part in range(self.parts)], weight)
        return total / block.steps

    def _compare(self, backend, block, step, rows, rates, signals, weight) -> float:
        raise NotImplementedError
