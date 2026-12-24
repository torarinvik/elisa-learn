"""Examples kept for rehearsal."""

from __future__ import annotations

from array import array
from itertools import accumulate
from typing import TYPE_CHECKING

from .._callers import Closed
from .._credit._buffers import flat, zeros
from .._handles import Handle, done
from .._library_calls import choice, lend, quick, sizing, whole

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._types import FilePath, Numbers


class Rehearsal(Closed):
    """Keep a fair sample of all examples seen, to learn from again beside new ones.

    The keywords name an example's parts and say how many numbers each has,
    such as inputs=8, targets=2, or a whole sequence's. Every example ever
    added is as likely to be among the `capacity` kept as any other.
    """

    def __init__(self, capacity: int, *, seed: int = 0, **widths: int) -> None:
        if capacity < 1 or not widths or min(widths.values()) < 1:
            raise ValueError("Rehearsal needs a capacity, and the width of every part of an example")
        self._widths = widths
        self._handle = Handle("rehearsal", whole(capacity), *lend(array("Q", widths.values())), choice(seed))

    @classmethod
    def load(cls, path: FilePath, *names: str) -> Self:
        """The examples that a file holds, whose parts get these names, in the order they were made with."""
        kept = cls.__new__(cls)
        kept._handle = Handle.load("rehearsal", path)
        widths = array("Q", bytes(8 * sizing("rehearsal_parts")(kept._handle.number)))
        done(quick("rehearsal_widths")(kept._handle.number, *lend(widths)))
        if len(set(names)) != len(widths) or len(names) != len(widths):
            raise ValueError(f"name each of the {len(widths)} parts of an example")
        kept._widths = dict(zip(names, widths))
        return kept

    def save(self, path: FilePath) -> None:
        """Keep the examples in a file, for load()."""
        self._handle.save(path)

    @property
    def seen(self) -> int:
        """How many examples there ever were."""
        return sizing("rehearsal_seen")(self._handle.number)

    def __len__(self) -> int:
        return sizing("rehearsal_count")(self._handle.number)

    def add(self, **parts: Numbers) -> None:
        """Take in examples, a row of each part for every one."""
        if parts.keys() != self._widths.keys():
            raise ValueError(f"an example has {', '.join(self._widths)}")
        rows = {name: flat(parts[name], name) for name in self._widths}
        counts = {divmod(len(values), self._widths[name]) for name, values in rows.items()}
        (examples, rest), *others = counts
        if others or rest:
            raise ValueError("every part must have a row for each example")
        packed = array("f")
        for values in rows.values():
            packed.frombytes(memoryview(values).cast("B"))
        done(quick("rehearsal_add")(self._handle.number, whole(examples), *lend(packed)))

    def sample(self, count: int) -> dict[str, array[float]]:
        """Some examples, drawn evenly with replacement: each part's rows, flat."""
        if not self.seen:
            raise ValueError("there are no examples yet")
        rows = zeros(count * sum(self._widths.values()))
        done(quick("rehearsal_sample")(self._handle.number, whole(count), *lend(rows)))
        ends = accumulate(count * width for width in self._widths.values())
        return {name: rows[end - count * width:end] for (name, width), end in zip(self._widths.items(), ends)}
