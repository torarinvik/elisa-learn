"""The interface every objective follows."""

from __future__ import annotations

from math import isnan
from typing import TYPE_CHECKING, ClassVar, Final

from .._arguments import _finite_fp32
from .._credit._buffers import flat
from .._layers import _cpu_backend
from ._records import Kind, Record

if TYPE_CHECKING:
    from collections.abc import Mapping
    from types import ModuleType

    from typing_extensions import Buffer, Self

    from .._types import Floats, Goal, Numbers

# Where the library reads a setting: the attributes of ready objectives, by the names in their records.
_SETTINGS: Final = {name: name for name in ("any_right", "floor", "even", "knee", "margin", "temperature", "gamma")}
_SETTINGS.update(parts="size", quantiles="size", group="size")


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

    # What the library calls a ready objective, for exactly the class that says so: a class made from it is the caller's own.
    _kind: ClassVar[Kind] = Kind.OWN
    # The inputs that a ready objective reads. It cannot do without any but the precision.
    _reads: ClassVar[tuple[str, ...]] = ()
    _record: Record

    def __new__(cls, *_: object, **__: object) -> Self:
        made = super().__new__(cls)
        object.__setattr__(made, "_record", Record(kind=cls.__dict__.get("_kind", Kind.OWN)))
        return made

    def __setattr__(self, name: str, value: object) -> None:
        """Set an attribute, also where the library reads it."""
        if name == "weight":
            self._record.weight = value
        elif name in _SETTINGS and self._record.kind:
            setattr(self._record, _SETTINGS[name], value)
        object.__setattr__(self, name, value)

    def _lend(self, record: Record, held: list[object]) -> None:
        """Complete the copy of the record that a call reads with what cannot be kept there. HELD outlives the call."""

    def _took(self, record: Record) -> None:
        """Keep what a call changed in that copy."""

    def __init__(self, weight: float = 1.0) -> None:
        self.weight: float = _finite_fp32(weight, "weight")

    def _refused(self, block: Block) -> ValueError:
        """Why the library cannot compare this block with what the objective needs."""
        missing = set(self._reads) - {"precision"} - block._inputs.keys()
        if missing:
            return ValueError(f"this objective needs {min(missing)}")
        return ValueError(f"{type(self).__name__} cannot read buffers of these sizes, or a rate that is not a number")

    def add(self, rates: Buffer, signals: Floats, **inputs: Numbers) -> float:
        """Add the objective's signals for `rates` to `signals` and return its loss, unweighted."""
        block = Block(rates, inputs)
        loss = self._add(_cpu_backend(), block, flat(signals, "signals"), self.weight)
        if isnan(loss):
            raise self._refused(block)
        return loss

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        raise NotImplementedError

    def _goal(self) -> Goal:
        """What the native code needs to find the signals of many steps by itself."""
        raise TypeError(f"{type(self).__name__} does not compare each row's outputs with what they should have been")


class PairedObjective(Objective):
    """An objective that compares equal parts of each step's batch with one another."""

    parts = 2

    def _refused(self, block: Block) -> ValueError:
        if block.batch % self.parts:
            return ValueError(f"{type(self).__name__} splits each step's batch into {self.parts} equal parts")
        return super()._refused(block)
