"""Flat FP32 buffers and the ways to look at them."""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from typing import TYPE_CHECKING

from .._arguments import _ZERO
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Iterator

    from .._types import Numbers, Floats
    from ._signal_trainer import SignalTrainer

MISSING = float("nan")


class _PackedGates:
    """A complete layer-major gate buffer for one trainer and batch shape."""

    __slots__ = ("rows", "trainer", "values")

    def __init__(self, trainer: SignalTrainer, rows: int, values: Floats) -> None:
        self.trainer: SignalTrainer = trainer
        self.rows: int = rows
        self.values: Floats = values


def zeros(size: int) -> array[float]:
    return _ZERO * size


def numbers(values: Numbers) -> array[float]:
    """The numbers in a sequence, or in the sequences it holds, as a flat FP32 array. None is a missing one."""
    values = values if isinstance(values, (list, tuple)) else list(values)  # type: ignore[arg-type]  # nothing else lists none
    try:
        return array("f", values)  # type: ignore[arg-type]  # a TypeError says that the numbers lie in sequences
    except TypeError:
        return array("f", _each_number(values))


def _each_number(values: Iterable[float | None | Numbers]) -> Iterator[float]:
    for value in values:
        if isinstance(value, (Iterable, memoryview)):
            yield from _each_number(value)
        else:
            yield MISSING if value is None else value  # type: ignore[misc]  # what holds no numbers is one


def flat(values: Numbers, name: str = "values") -> Floats:
    """A buffer of FP32 values, or numbers in sequences, whatever their shape, as one row."""
    if type(values) is array and values.typecode == "f":
        return values
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        return numbers(values)
    if view.format != "f":
        raise TypeError(f"{name} expects FP32 values")
    if not view.c_contiguous:
        view = memoryview(view.tobytes()).cast("f")
    return view if view.ndim == 1 else view.cast("B").cast("f")  # type: ignore[return-value]  # FP32, as checked above


def native_rows(values: Numbers, name: str = "values") -> Floats:
    """FP32 values for a native view: a C-contiguous FP32 buffer of any shape is borrowed as it
    is, in row-major order; anything else is made one row by flat."""
    if type(values) is memoryview and values.format == "f" and values.c_contiguous:
        return values  # type: ignore[return-value]  # FP32, as its format says
    return flat(values, name)


def copied(values: Numbers) -> array[float]:
    """A flat FP32 copy of a buffer, whatever its shape, or of the numbers something holds."""
    if type(values) is array and values.typecode == "f":
        return values[:]
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        return numbers(values)
    if view.format != "f":
        return numbers(view.tolist())
    copy = array("f")
    copy.frombytes(view.cast("B") if view.c_contiguous else view.tobytes())
    return copy


class Workspace:
    """Buffers that are kept from call to call, as making a large one anew can take longer than filling it."""

    def __init__(self) -> None:
        self._kept: dict[str, memoryview[float]] = {}

    def take(self, name: str, size: int) -> memoryview[float]:
        """A buffer of FP32 values, whatever they are. The next one of this name may be the same."""
        kept = self._kept.get(name)
        if kept is None or len(kept) < size:
            kept = self._kept[name] = memoryview(zeros(size))
        return kept if len(kept) == size else kept[:size]


def frames_view(values: Floats, shape: tuple[int, ...], *, offset: int = 0) -> memoryview[float]:
    """Consecutive FP32 values of a flat buffer as a live array of `shape`."""
    size = 1
    for length in shape:
        size *= length
    return as_view(values)[offset:offset + size].cast("B").cast("f", shape)
