"""The interface every objective follows."""

from __future__ import annotations

from math import isnan
from typing import TYPE_CHECKING

from .._arguments import _finite_fp32
from .._credit._buffers import flat
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from typing_extensions import Buffer

    from .._types import Floats, Goal, Numbers


class Block:
    """A block of rates as objectives see it, with the other buffers they compare it with."""

    steps: int
    batch: int
    width: int

    def __init__(self, rates: Buffer, inputs: Mapping[str, Numbers]) -> None:
        view = memoryview(rates)
        if view.ndim == 2:
            self.steps, (self.batch, self.width) = 1, view.shape  # type: ignore[misc]  # every view has a shape
        elif view.ndim == 3:
            self.steps, self.batch, self.width = view.shape  # type: ignore[misc]  # the same
        else:
            raise ValueError("rates must have shape (steps, batch, width) or (batch, width)")
        self.rates = flat(view, "rates")
        self._inputs = inputs

    @property
    def rows(self) -> int:
        return self.steps * self.batch

    def input(self, name: str) -> Floats:
        try:
            return flat(self._inputs[name], name)
        except KeyError:
            raise ValueError(f"this objective needs {name}") from None


class Objective:
    """Something for a network's rates to aim at. `weight` scales its signals; zero turns it off."""

    def __init__(self, weight: float = 1.0) -> None:
        self.weight: float = _finite_fp32(weight, "weight")

    def add(self, rates: Buffer, signals: Floats, **inputs: Numbers) -> float:
        """Add the objective's signals for `rates` to `signals` and return its loss, unweighted."""
        block = Block(rates, inputs)
        loss = self._add(_cpu_backend(), block, flat(signals, "signals"), self.weight)
        if isnan(loss):
            raise ValueError(f"{type(self).__name__} cannot read buffers of these sizes, or a rate that is not a number")
        return loss

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        raise NotImplementedError

    def _goal(self) -> Goal:
        """What the native code needs to find the signals of many steps by itself."""
        raise TypeError(f"{type(self).__name__} does not compare each row's outputs with what they should have been")


class PairedObjective(Objective):
    """An objective that compares equal parts of each step's batch with one another."""

    parts = 2

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        if block.batch % self.parts:
            raise ValueError(f"{type(self).__name__} splits each step's batch into {self.parts} equal parts")
        return self._compare_block(backend, block, signals, weight)

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        raise NotImplementedError
