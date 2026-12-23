"""Numbers and labels as Elisa Learn's evaluation measures take them, and the calls that score them.

The measures themselves are in `src/evaluation`. A contiguous buffer of
floats, such as `predict` returns, is lent without a copy.
"""

from __future__ import annotations

from array import array
from collections.abc import Iterable
from ctypes import (
    POINTER,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_size_t,
    c_uint64,
    sizeof,
)
from functools import lru_cache
from operator import index
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from . import _library_binding
from ._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from ctypes import Array
    from typing import Union

    from ._types import Labels, Measurable

    # Labels that integers() has gone through.
    Whole = Union[Sequence[int], Array[c_int64]]

_KINDS: Final = {"f": c_float, "d": c_double}
_NO_SUCH_LABEL: Final = 8
_LABELS: Final = (POINTER(c_int64), c_size_t)
_COUNTS: Final = (POINTER(c_uint64), c_size_t)
_SCORES: Final = (POINTER(c_double), c_size_t)
# The parameters after the rates of each function, as elisa_learn.h declares them.
_OF_RATES: Final = {
    "predict": (c_uint64, *_LABELS),
    "top": (c_uint64, *_LABELS, c_uint64, *_SCORES),
    "confusion": (c_uint64, *_LABELS, *_COUNTS),
    "cross_entropy": (c_uint64, *_LABELS, c_double, *_SCORES),
    "roc_area": (c_uint64, *_LABELS, *_SCORES),
    "squared_error": (*_SCORES, *_SCORES),
    "absolute_error": (*_SCORES, *_SCORES),
    "determination": (*_SCORES, c_uint64, *_SCORES),
}


class Values(NamedTuple):
    """Rows of one width in one piece."""

    flat: memoryview[float]
    dimensions: int
    rows: int
    width: int
    # How many rows the last frame of a sequence has.
    last: int

    def last_frame(self) -> Values:
        """The last frame of a sequence, and anything else as it is."""
        if self.dimensions < 3:
            return self
        return Values(self.flat[len(self.flat) - self.last * self.width:], 2, self.last, self.width, self.last)


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    signatures: dict[str, tuple[Any, ...]] = {
        f"{name}_{suffix}": (POINTER(kind), c_size_t, *rest)
        for name, rest in _OF_RATES.items() for suffix, kind in (("f32", c_float), ("f64", c_double))}
    signatures["class_scores"] = (*_COUNTS, *_SCORES, *_COUNTS)
    signatures["balanced_accuracy"] = (*_COUNTS, c_uint64, *_SCORES)
    signatures["one_hot"] = (*_LABELS, c_uint64, *_SCORES)
    return _library_binding.functions("", signatures, c_int32)


def call(name: str, *arguments: object, labels: Whole | None = None, classes: int = 0) -> None:
    """Call a function without rates; `labels` and `classes` say which label a refusal is about."""
    status = _functions()[name](*arguments)
    if not status:
        return
    if status == _NO_SUCH_LABEL and labels is not None:
        position = next(place for place, label in enumerate(labels) if not 0 <= label < classes)
        raise ValueError(f"labels[{position}] is {labels[position]}, outside 0 to {classes - 1}")
    raise ValueError(_library_binding.explained(status))


def score(name: str, values: Values, *arguments: object, labels: Whole | None = None) -> None:
    """Call the form of a function for the precision of `values`."""
    letter = values.flat.format
    pointer, count = _library_binding.lent(values.flat, _KINDS[letter], letter)
    call(f"{name}_f{8 * sizeof(_KINDS[letter])}", pointer, count, *arguments, labels=labels, classes=values.width)


def one_score(name: str, values: Values, *arguments: object, labels: Whole | None = None) -> float:
    """What a function that gives one number answers."""
    answer = c_double()
    score(name, values, *arguments, answer, 1, labels=labels)
    return answer.value


def integers(labels: Labels) -> Array[c_int64]:
    """Labels as the library reads them: a contiguous buffer of 64-bit integers without a copy."""
    try:
        view = memoryview(labels)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        view = None
    if view is not None and _lendable(view):
        whole = c_int64 * len(view)
        return whole.from_buffer_copy(view) if view.readonly else whole.from_buffer(view)
    listed = [index(label) for label in labels]  # type: ignore[union-attr]  # other buffers are iterable too
    return (c_int64 * len(listed))(*listed)


def _lendable(view: memoryview[Any]) -> bool:
    """Whether these are 64-bit integers in one piece."""
    whole = view.format in ("q", "l") and view.itemsize == sizeof(c_int64)
    return whole and view.nbytes > 0 and view.ndim == 1 and view.c_contiguous


def row_labels(values: Values, labels: Labels) -> Array[c_int64]:
    """One label for each row."""
    whole = integers(labels)
    if len(whole) != values.rows:
        raise ValueError(f"expected {values.rows} labels, received {len(whole)}")
    return whole


def packed(values: Measurable, name: str) -> Values:
    """A row, a matrix or a sequence of matrices, from a buffer or from nested iterables."""
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        return _packed_lists(values, name)
    shape: tuple[int, ...] = view.shape or ()
    if view.format not in _KINDS or not view.c_contiguous or not 1 <= view.ndim <= 3 or not view.nbytes:
        return _packed_lists(view.tolist(), name)
    width = shape[-1] if len(shape) > 1 else 1
    rows = view.nbytes // view.itemsize // width
    flat: Any = view if view.ndim == 1 else view.cast("B").cast(view.format)  # type: ignore[call-overload]  # FP32 or FP64
    return Values(flat, view.ndim, rows, width, shape[-2] if len(shape) > 1 else rows)


def _packed_lists(values: Measurable, name: str) -> Values:
    listed = _listed(values)
    dimensions, first = 0, listed
    while isinstance(first, list) and first:
        dimensions, first = dimensions + 1, first[0]
    if isinstance(first, list) or not 1 <= dimensions <= 3:
        raise ValueError(f"{name} must be a row, a matrix or a sequence, and hold at least one row")
    frames = [[[value] for value in listed]] if dimensions == 1 else [listed] if dimensions == 2 else listed
    rows = [row for frame in frames for row in frame]
    width = len(rows[0])
    if any(len(row) != width for row in rows):
        raise ValueError(f"every row of {name} must hold {width} values")
    flat = array("d", [value for row in rows for value in row])
    return Values(memoryview(flat), dimensions, len(rows), width, len(frames[-1]))


def _listed(values: object) -> Any:  # noqa: ANN401 - lists as deep as the values are nested
    """Nested iterables as nested lists."""
    return [_listed(value) for value in values] if isinstance(values, Iterable) else values
