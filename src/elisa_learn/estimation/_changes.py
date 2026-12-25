"""Telling a lasting change from a passing one."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint64
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple

from .._callers import ShownArray
from .._credit._buffers import flat
from .._handles import Handle
from .._library_calls import count, lend, quick, whole
from ._saved import Kept, settled

if TYPE_CHECKING:
    from .._types import Numbers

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


class ChangeDetector(Kept):
    """Notice when errors, or any other numbers, have changed for good.

    It learns what is usual for each feature and sums up how far values run
    past it, less a `slack` that ordinary noise stays within. A lasting change
    adds up to `limit`; a single wild value counts no more than `spike`, so it
    never does on its own. All three are in standard deviations. Once a change
    is found, learning what is usual starts anew.
    """

    _KIND = "owned_changes"

    def __init__(self, features: int = 1, *, rate: float = 0.005, settle: int = 50, slack: float = 0.5,
                 limit: float = 10.0, spike: float = 3.0) -> None:
        features = int(features)
        if features < 1 or not 0.0 < rate <= 1.0 or settle < 2 or not 0.0 < spike < limit or slack < 0.0:
            raise ValueError("ChangeDetector needs features, a rate in (0, 1], settle of at least two, "
                             "and a spike below its limit")
        self._hold(Handle(self._KIND, whole(features), byref(_Rule(rate, settle, slack, limit, spike))))

    def __getstate__(self) -> dict[str, Any]:
        return {"_cells": array("d", self._cells), "_rule": _Rule(*self._settings)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._hold(Handle(self._KIND, *lend(state["_cells"]), byref(state["_rule"]), how="over"))

    @property
    def usual(self) -> array[float]:
        """What each feature's values usually are."""
        return ShownArray(array("d", self._cells[:len(self._cells) // 8]), "copy it with [:] first")

    def observe(self, values: Numbers) -> Change | None:
        """Take in rows of values, up to the first row that settles a change, and return that change if any."""
        changed, row = array("I", bytes(4 * (len(self._cells) // 8))), c_uint64()
        settled(quick("changes_watch")(*lend(self._cells), *lend(flat(values)), lend(self._settings)[0], *lend(changed), byref(row), count(1)),
                "values must be whole rows of features")
        if not row.value:
            return None
        return Change(row.value - 1, {feature: _KINDS[kind] for feature, kind in enumerate(changed) if kind})
