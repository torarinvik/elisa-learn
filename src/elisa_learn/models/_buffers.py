"""Flat FP32 buffers whose rows hold several things side by side."""

from __future__ import annotations

from array import array
from operator import index
from typing import TYPE_CHECKING, Any, SupportsIndex, TypedDict, Union

from .._credit._buffers import Workspace, copied, flat, frames_view, zeros
from .._layers import _cpu_backend
from ..objectives import MixtureLikelihood, probabilities

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

    from .._types import Floats, Lent, Numbers
    from ..objectives._outcomes import ChoiceLikelihood

    # What was done in each row, None or a number that is not one where that is unknown.
    ActionRows = Union[Numbers, Iterable[Union[SupportsIndex, None]]]
    # The likeliest actions of each row.
    Proposals = Union[list[list[int]], list[list[tuple[float, ...]]]]


def beside(kept: Workspace, name: str, *parts: tuple[Floats, int]) -> memoryview[float]:
    """Rows that hold each (values, width) pair's row side by side, in a buffer of the Workspace `kept`."""
    values, width = parts[0]
    rows, total = len(values) // width, sum(size for _, size in parts)
    joined, first = kept.take(name, rows * total), 0
    for values, width in parts:
        if not _cpu_backend().put_columns(values, width, joined, total, first):
            raise ValueError("every part needs as many rows as the others")
        first += width
    return joined


def columns(values: Floats, width: int, first: int, count: int, into: Floats | None = None) -> Floats:
    """Some columns of the rows of a buffer, in a new one or in the one given."""
    taken = zeros(len(values) // width * count) if into is None else into
    _cpu_backend().take_columns(values, width, first, taken, count)
    return taken


def leading(actions: Actions, error: ChoiceLikelihood | MixtureLikelihood, answers: Floats, count: int) -> Proposals:
    """The `count` likeliest actions of each row of an inverse model's outputs, the likeliest first."""
    backend, width = _cpu_backend(), actions.width
    if not isinstance(error, MixtureLikelihood):
        rows, kept = len(answers) // width, min(count, width)
        best = array("I", bytes(4 * rows * kept))
        backend.goal_choices(probabilities(answers, width), width, best)
        return memoryview(best).cast("B").cast("I", (rows, kept)).tolist()  # type: ignore[return-value]  # nested by its shape
    rows, kept = len(answers) // error.outputs(width), min(count, error.parts)
    best = zeros(rows * kept * width)
    backend.goal_vectors(answers, error.parts, width, best)
    found: list[list[list[float]]] = frames_view(best, (rows, kept, width)).tolist()  # type: ignore[assignment]  # nested by its shape
    return [[tuple(vector) for vector in vectors] for vectors in found]


class Taken(TypedDict):
    """What is done in each row, as the native code reads it: choices from one up, or vectors, and the other empty."""
    choices: Lent
    vectors: Lent


class Actions:
    """What an agent can do: one of `count` actions, or a vector of `width` numbers.

    As a network's inputs, a choice is a one in its own column. None, or a
    number that is not one, is an action that is not known.
    """
    width: int

    def __init__(self, count: SupportsIndex | None = None, width: SupportsIndex | None = None) -> None:
        if (count is None) == (width is None):
            raise ValueError(
                "give actions, how many there are to choose from, or action_width, how many numbers one has")
        self.discrete: bool = count is not None
        self.width, self._kept = index(width if count is None else count), Workspace()  # type: ignore[arg-type]  # one is given
        if self.width < 1:
            raise ValueError("there must be something to do")

    def encode(self, actions: ActionRows) -> memoryview[int]:
        """Check choices once, so that learning from them again needs no work in Python."""
        listed: Sequence[Any] = (
            actions if isinstance(actions, (list, tuple, array)) else list(actions))  # type: ignore  # rows of any kind
        unknown = [row for row, action in enumerate(listed) if action is None] if None in listed else ()
        try:
            known = [0 if action is None else action for action in listed] if unknown else listed
            chosen = array("I", known)  # type: ignore[arg-type]  # a TypeError says what has no index
        except OverflowError:
            chosen = array("I", [self.width])
        if not _cpu_backend().choices_from_one(chosen, self.width):
            raise ValueError("actions contains an index outside the model")
        for row in unknown:
            chosen[row] = 0
        return memoryview(chosen.tobytes()).cast("I")

    def known(self, actions: ActionRows, rows: int) -> Sequence[int]:
        """One more than each row's choice, or one for a known vector; zero for an unknown action."""
        chosen: Sequence[int] | memoryview[int]
        if self.discrete:
            encoded = isinstance(actions, memoryview) and actions.format == "I"
            chosen = actions if encoded else self.encode(actions)  # type: ignore[assignment]  # a view of indices
        else:
            chosen = array("I", bytes(4 * rows))
            values = rows_of(actions, self.width, "actions")
            if len(values) != rows * self.width:
                chosen = ()
            else:
                _cpu_backend().known_rows(values, chosen)
        if len(chosen) != rows:
            raise ValueError(f"actions must have one for each of {rows} rows")
        return chosen

    def rows(self, actions: ActionRows, rows: int) -> Taken:
        """What is done in each of so many rows, as the native code reads it."""
        if self.discrete:
            return {"choices": self.known(actions, rows), "vectors": array("f")}
        vectors = rows_of(actions, self.width, "actions")
        if len(vectors) != rows * self.width:
            raise ValueError(f"actions must have one for each of {rows} rows")
        return {"choices": array("I"), "vectors": vectors}

    def inputs(self, actions: ActionRows, known: Sequence[int]) -> Floats:
        """The network inputs that tell of some actions, live until the next ones."""
        if not self.discrete:
            values = copied(rows_of(actions, self.width, "actions"))
            _cpu_backend().fill_missing(values)
            return values
        marks = self._kept.take("marks", len(known) * self.width)
        _cpu_backend().mark_indices(known, marks)
        return marks


def rows_of(values: ActionRows, width: int, name: str) -> Floats:
    """Rows of values as one flat buffer: the caller's own, if it holds FP32 values. None among them is missing."""
    try:
        packed = flat(values)  # type: ignore[arg-type]  # a TypeError says that they are not FP32 numbers
    except TypeError:
        packed = copied(values)  # type: ignore[arg-type]  # which reads whatever has an index as a number
    if not len(packed) or len(packed) % width:
        raise ValueError(f"{name} must be rows of {width} numbers")
    return packed
