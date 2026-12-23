"""Batches with signals that are known beforehand, for one call that trains an expert network on all of them."""

from __future__ import annotations

from array import array
from ctypes import c_char_p, c_size_t
from dataclasses import dataclass
from enum import IntFlag
from operator import index
from sys import version_info
from typing import TYPE_CHECKING, Any, Final, NamedTuple, SupportsIndex

from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend
from .._library_calls import lend

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._types import Floats, Numbers

# Python 3.9 has no slots for data classes.
_SLOTS: Final = {"slots": True} if version_info >= (3, 10) else {}
_NONE: Final = lend(array("f"))


class RouteFlags(IntFlag):
    """Operations requested after a route's inputs and signals are supplied."""

    UPDATE = 1
    EXPLORE = 2
    INPUT_SIGNALS = 4


_UPDATE = RouteFlags.UPDATE.value
_EXPLORE = RouteFlags.EXPLORE.value
_INPUT_SIGNALS = RouteFlags.INPUT_SIGNALS.value
_ALL_FLAGS = _UPDATE | _EXPLORE | _INPUT_SIGNALS
_UPDATE_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & _UPDATE)
_BACKWARD_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & _INPUT_SIGNALS)


@dataclass(frozen=True, **_SLOTS)
class TrainingRoute:
    """One batch of rows. Set update=False to accumulate into the next batch."""

    inputs: Numbers
    signals: Numbers
    explore: bool = False
    update: bool = True
    input_signals: bool = False

    def __post_init__(self) -> None:
        if type(self.explore) is not bool:
            raise TypeError("explore must be a bool")
        if type(self.update) is not bool:
            raise TypeError("update must be a bool")
        if type(self.input_signals) is not bool:
            raise TypeError("input_signals must be a bool")


class PackedRouteResult(NamedTuple):
    """Flat answers in route order and input signals for requesting routes."""

    answers: array[float]
    input_signals: array[float] | None


class PackedTrainingRoutes:
    """A packed catalogue of input and signal batches and the order to train them.

    `batches` selects batch indices from the two flat FP32 catalogues.
    `flags` gives one combination of RouteFlags per route. It defaults to
    updating after every route. The final route must update. Optional
    `rates` supplies one FP32 learning rate per update, in update order.
    """

    __slots__ = ("_batch_size", "_batches", "_flags", "_inputs", "_largest", "_requested", "_signals", "_rates")

    def __init__(self, inputs: Numbers, signals: Numbers, batches: Iterable[int], *, batch_size: SupportsIndex,
                 flags: Iterable[SupportsIndex] | None = None, rates: Iterable[float] | None = None) -> None:
        self._batch_size = index(batch_size)
        if self._batch_size <= 0:
            raise ValueError("batch_size must be positive")
        batch_ids = array("I", batches)
        self._flags = encoded = bytes([_UPDATE]) * len(batch_ids) if flags is None else bytes(flags)
        if not encoded or len(encoded) != len(batch_ids) or not encoded[-1] & _UPDATE:
            raise ValueError("supply one flag per route and end with an update")
        if max(encoded) > _ALL_FLAGS:
            raise ValueError("unknown packed route flags")
        self._inputs, self._signals = flat(inputs, "inputs"), flat(signals, "signals")
        self._batches, self._largest = batch_ids, max(batch_ids)
        # How many routes want to know what their signals ask of the inputs.
        self._requested = sum(map(encoded.count, _BACKWARD_FLAGS))
        self._rates: memoryview[float] | None = None
        if rates is not None:
            # A copy that nobody else can change is checked, and then used.
            snapshot = memoryview(array("f", rates).tobytes())
            words = snapshot.cast("I")
            if len(words) != sum(map(encoded.count, _UPDATE_FLAGS)) or not _cpu_backend().finite_fp32_bits(words):
                raise ValueError("supply one finite learning rate per packed route update")
            self._rates = snapshot.cast("f")

    def __len__(self) -> int:
        return len(self._flags)

    def _result(self, inputs: int, outputs: int) -> PackedRouteResult:
        """Room for what a mixture of these widths answers."""
        read, answered = self._batch_size * inputs, self._batch_size * outputs
        count, left = divmod(len(self._inputs), read)
        if left or count <= self._largest:
            raise ValueError("packed routes select outside complete input batches")
        if len(self._signals) != count * answered:
            raise ValueError("packed inputs and signals must contain the same number of complete batches")
        return PackedRouteResult(zeros(len(self) * answered), zeros(self._requested * read) if self._requested else None)

    def _lent(self) -> tuple[Any, ...]:
        """The schedule, as the library takes it."""
        return (*lend(self._inputs), *lend(self._signals), *lend(self._batches), c_char_p(self._flags), c_size_t(len(self)),
                *(_NONE if self._rates is None else lend(self._rates)))

    def _apart(self, result: PackedRouteResult) -> list[tuple[array[float], array[float] | None]]:
        """The answers and the input signals of each route in buffers of their own."""
        answered, below = len(result.answers) // len(self), result.input_signals
        read = len(below) // self._requested if below is not None else 0
        wanted = iter(range(0, self._requested * read, read or 1))
        starts = [next(wanted) if flags & _INPUT_SIGNALS else None for flags in self._flags]
        return [(result.answers[place * answered:(place + 1) * answered],
                 None if start is None or below is None else below[start:start + read]) for place, start in enumerate(starts)]


def joined(parts: Iterable[Floats | array[int]], letter: str = "f") -> array[Any]:
    """These numbers one after another in a buffer of their own."""
    whole = array(letter)
    whole.frombytes(b"".join(parts))
    return whole


def pack(routes: Iterable[TrainingRoute], inputs: int, outputs: int) -> PackedTrainingRoutes:
    """The routes one after another in one catalogue."""
    listed = [(flat(route.inputs, "inputs"), flat(route.signals, "signals"),
               route.update * _UPDATE | route.explore * _EXPLORE | route.input_signals * _INPUT_SIGNALS) for route in routes]
    if not listed or not listed[-1][2] & _UPDATE:
        raise ValueError("supply at least one route and end with an update")
    seen, asked, _ = listed[0]
    rows = len(seen) // inputs
    if not rows or any(len(given) != rows * inputs or len(wanted) != rows * outputs for given, wanted, _ in listed):
        raise ValueError("all routes must contain the same positive number of complete input and signal rows")
    if len(listed) > 1:
        seen, asked = joined(given for given, _, _ in listed), joined(wanted for _, wanted, _ in listed)
    return PackedTrainingRoutes(seen, asked, range(len(listed)), batch_size=rows, flags=bytes(flags for _, _, flags in listed))
