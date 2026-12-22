"""Which branches of a search to follow, decided by the native library."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

_FULL, _ROOM = 23, 64


class _BranchSearch:
    """Candidates are numbered from one in the order they are offered, and zero is where the search starts."""

    def __init__(self, *, queueing: bool, width: int, horizon: int, budget: int) -> None:
        from .._layers import _cpu_backend

        self._backend = _cpu_backend()
        # No branch has more steps than there are candidates, and no round continues more branches.
        self._settings = queueing, min(width, budget), min(horizon, budget), budget
        self.queueing = queueing
        self._room = min(_ROOM, budget)
        self._cells = self._made(self._room)
        self._chosen, self._outcome = array("Q", bytes(8 * self._settings[1])), array("Q", bytes(32))
        self._checked(self._backend.search_begin(*self._cells, *self._settings, self._room))

    def _made(self, room: int) -> tuple[Any, Any]:
        return array("Q", bytes(8 * self._backend.search_counts(room))), array("d", bytes(8 * (room + 1)))

    def offer(self, parents: Sequence[int], scores: Sequence[float], finished: Sequence[int],
              states: Sequence[int]) -> Sequence[int]:
        """Take one round of candidates, and return the numbers of those to continue; none ends the search."""
        needed = self.evaluated + len(parents)
        if needed > self._room:
            self._grow(needed)
        self._checked(self._backend.search_offer(*self._cells, array("Q", parents), array("d", scores),
                                                 array("I", finished), array("Q", states), self._chosen, self._outcome))
        return self._chosen[:self._outcome[0]]

    def _grow(self, needed: int) -> None:
        room = min(max(needed, 2 * self._room), self._settings[-1])
        larger = self._made(room)
        self._checked(self._backend.search_move(*self._cells, *larger, room))
        self._cells, self._room = larger, room

    @property
    def best(self) -> int:
        """The best candidate, or zero before there is one."""
        return self._outcome[1]

    @property
    def evaluated(self) -> int:
        """How many candidates have been offered."""
        return self._outcome[2]

    @property
    def followed(self) -> int:
        """How many candidates have been chosen."""
        return self._outcome[3]

    @staticmethod
    def _checked(status: int) -> None:
        if status:
            raise RuntimeError(f"the CPU backend refused a round of the search (status {status})")
