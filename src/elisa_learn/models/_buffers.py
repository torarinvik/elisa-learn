"""Flat FP32 buffers whose rows hold several things side by side."""

from __future__ import annotations

from array import array
from operator import index

from .._credit._buffers import Workspace, copied, flat, frames_view, zeros
from .._layers import _cpu_backend
from ..objectives import probabilities


def beside(kept, name, *parts):
    """Rows that hold each (values, width) pair's row side by side, in a buffer of the Workspace `kept`."""
    values, width = parts[0]
    rows, total = len(values) // width, sum(size for _, size in parts)
    joined, first = kept.take(name, rows * total), 0
    for values, width in parts:
        if not _cpu_backend().put_columns(values, width, joined, total, first):
            raise ValueError("every part needs as many rows as the others")
        first += width
    return joined


def columns(values, width, first, count, into=None):
    """Some columns of the rows of a buffer, in a new one or in the one given."""
    taken = zeros(len(values) // width * count) if into is None else into
    _cpu_backend().take_columns(values, width, first, taken, count)
    return taken


def leading(actions, error, answers, count):
    """The `count` likeliest actions of each row of an inverse model's outputs, the likeliest first."""
    backend, width = _cpu_backend(), actions.width
    if actions.discrete:
        rows, kept = len(answers) // width, min(count, width)
        best = array("I", bytes(4 * rows * kept))
        backend.goal_choices(probabilities(answers, width), width, best)
        return memoryview(best).cast("B").cast("I", (rows, kept)).tolist()
    rows, kept = len(answers) // error.outputs(width), min(count, error.parts)
    best = zeros(rows * kept * width)
    backend.goal_vectors(answers, error.parts, width, best)
    return [[tuple(vector) for vector in vectors] for vectors in frames_view(best, (rows, kept, width)).tolist()]


class Actions:
    """What an agent can do: one of `count` actions, or a vector of `width` numbers.

    As a network's inputs, a choice is a one in its own column. None, or a
    number that is not one, is an action that is not known.
    """

    def __init__(self, count=None, width=None):
        if (count is None) == (width is None):
            raise ValueError(
                "give actions, how many there are to choose from, or action_width, how many numbers one has")
        self.discrete = count is not None
        self.width, self._kept = index(count if self.discrete else width), Workspace()
        if self.width < 1:
            raise ValueError("there must be something to do")

    def encode(self, actions):
        """Check choices once, so that learning from them again needs no work in Python."""
        actions = actions if isinstance(actions, (list, tuple, array)) else list(actions)
        unknown = [row for row, action in enumerate(actions) if action is None] if None in actions else ()
        try:
            chosen = array("I", [0 if action is None else action for action in actions] if unknown else actions)
        except OverflowError:
            chosen = array("I", [self.width])
        if not _cpu_backend().choices_from_one(chosen, self.width):
            raise ValueError("actions contains an index outside the model")
        for row in unknown:
            chosen[row] = 0
        return memoryview(chosen.tobytes()).cast("I")

    def known(self, actions, rows):
        """One more than each row's choice, or one for a known vector; zero for an unknown action."""
        if self.discrete:
            encoded = isinstance(actions, memoryview) and actions.format == "I"
            chosen = actions if encoded else self.encode(actions)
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

    def rows(self, actions, rows):
        """What is done in each of so many rows, as the native code reads it."""
        if self.discrete:
            return {"choices": self.known(actions, rows), "vectors": array("f")}
        vectors = rows_of(actions, self.width, "actions")
        if len(vectors) != rows * self.width:
            raise ValueError(f"actions must have one for each of {rows} rows")
        return {"choices": array("I"), "vectors": vectors}

    def inputs(self, actions, known):
        """The network inputs that tell of some actions, live until the next ones."""
        if not self.discrete:
            values = copied(rows_of(actions, self.width, "actions"))
            _cpu_backend().fill_missing(values)
            return values
        marks = self._kept.take("marks", len(known) * self.width)
        _cpu_backend().mark_indices(known, marks)
        return marks


def rows_of(values, width, name):
    """Rows of values as one flat buffer: the caller's own, if it holds FP32 values. None among them is missing."""
    try:
        values = flat(values)
    except TypeError:
        values = copied(values)
    if not len(values) or len(values) % width:
        raise ValueError(f"{name} must be rows of {width} numbers")
    return values
