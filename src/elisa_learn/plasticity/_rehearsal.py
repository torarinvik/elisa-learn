"""Examples kept for rehearsal."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from .._types import Numbers


class Rehearsal:
    """Keep a fair sample of all examples seen, to learn from again beside new ones.

    The keywords name an example's parts and say how many numbers each has,
    such as inputs=8, targets=2, or a whole sequence's. Every example ever
    added is as likely to be among the `capacity` kept as any other.
    """

    def __init__(self, capacity: int, *, seed: int = 0, **widths: int) -> None:
        if capacity < 1 or not widths or min(widths.values()) < 1:
            raise ValueError("Rehearsal needs a capacity, and the width of every part of an example")
        self._widths, self._capacity, self._seed = widths, int(capacity), int(seed)
        self._parts = {name: zeros(self._capacity * width) for name, width in widths.items()}
        self.seen = self._drawn = 0

    def __len__(self) -> int:
        return min(self.seen, self._capacity)

    def add(self, **parts: Numbers) -> None:
        """Take in examples, a row of each part for every one."""
        rows = {name: flat(values, name) for name, values in parts.items()}
        if rows.keys() != self._widths.keys():
            raise ValueError(f"an example has {', '.join(self._widths)}")
        counts = {len(values) / self._widths[name] for name, values in rows.items()}
        if len(counts) != 1 or not min(counts).is_integer():
            raise ValueError("every part must have a row for each example")
        for name, values in rows.items():
            seen = _cpu_backend().keep_examples(self._parts[name], self._widths[name], self.seen, values, self._seed)
        self.seen: int = seen

    def sample(self, count: int) -> dict[str, array[float]]:
        """Some examples, drawn evenly with replacement: each part's rows, flat."""
        if not self.seen:
            raise ValueError("there are no examples yet")
        drawn = {}
        for name, width in self._widths.items():
            drawn[name] = zeros(count * width)
            _cpu_backend().draw_examples(self._parts[name], width, len(self), self._seed + 1, self._drawn, drawn[name])
        self._drawn += 1
        return drawn
