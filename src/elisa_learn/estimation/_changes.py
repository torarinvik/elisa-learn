"""Telling a lasting change from a passing one."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint64
from typing import TYPE_CHECKING, ClassVar, NamedTuple

from .._callers import Closed, ShownArray
from .._credit._buffers import flat
from .._library_calls import count, lend, quick
from ._saved import named, room_for, settled

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._types import FilePath, Numbers

_KINDS = {1: "size", 2: "spread"}


class _Rule(Structure):
    """When a drift counts as a change, as `ElisaLearnChangeRule` of the C library."""

    _fields_: ClassVar = [(name, c_double) for name in ("rate", "settle", "slack", "limit", "spike")]


class Change(NamedTuple):
    """A change that ChangeDetector found.

    row is the row of observe()'s values that settled it, and features maps
    each changed feature to "size" where its values are larger or smaller than
    usual, or "spread" where they vary more or less.
    """

    row: int
    features: dict[int, str]


class ChangeDetector(Closed):
    """Notice when errors, or any other numbers, have changed for good.

    It learns what is usual for each feature and sums up how far values run
    past it, less a `slack` that ordinary noise stays within. A lasting change
    adds up to `limit`; a single wild value counts no more than `spike`, so it
    never does on its own. All three are in standard deviations. Once a change
    is found, learning what is usual starts anew.
    """

    def __init__(self, features: int = 1, *, rate: float = 0.005, settle: int = 50, slack: float = 0.5,
                 limit: float = 10.0, spike: float = 3.0) -> None:
        features = int(features)
        if features < 1 or not 0.0 < rate <= 1.0 or settle < 2 or not 0.0 < spike < limit or slack < 0.0:
            raise ValueError("ChangeDetector needs features, a rate in (0, 1], settle of at least two, "
                             "and a spike below its limit")
        self._rule = _Rule(rate, settle, slack, limit, spike)
        self._cells = array("d", bytes(64 * features))

    @property
    def usual(self) -> array[float]:
        """What each feature's values usually are."""
        return ShownArray(self._cells[:len(self._cells) // 8], "copy it with [:] first")

    def observe(self, values: Numbers) -> Change | None:
        """Take in rows of values, up to the first row that settles a change, and return that change if any."""
        changed, row = array("I", bytes(4 * (len(self._cells) // 8))), c_uint64()
        settled(quick("changes_watch")(*lend(self._cells), *lend(flat(values)), byref(self._rule), *lend(changed), byref(row), count(1)),
                "values must be whole rows of features")
        if not row.value:
            return None
        return Change(row.value - 1, {feature: _KINDS[kind] for feature, kind in enumerate(changed) if kind})

    def save(self, path: FilePath) -> None:
        """Write a checkpoint to `path`, replacing the file only once it is complete."""
        settled(quick("changes_save")(*lend(self._cells), byref(self._rule), named(path)))

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The detector that `save` wrote, or a program in Elisa or C."""
        detector = cls.__new__(cls)
        detector._cells, detector._rule = room_for("changes", path), _Rule()
        settled(quick("changes_load")(*lend(detector._cells), byref(detector._rule), named(path)))
        return detector
