"""Telling a lasting change from a passing one."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, NamedTuple

from .._layers import _cpu_backend
from .._credit._buffers import flat

if TYPE_CHECKING:
    from .._types import LentRecord, Numbers

_KINDS = {1: "size", 2: "spread"}


class Change(NamedTuple):
    """A change that ChangeDetector found.

    row is the row of observe()'s values that settled it, and features maps
    each changed feature to "size" where its values are larger or smaller than
    usual, or "spread" where they vary more or less.
    """

    row: int
    features: dict[int, str]


class ChangeDetector:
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
        self._features = features
        self._alarm: LentRecord = {"rate": float(rate), "settle": float(settle), "slack": float(slack),
                                   "limit": float(limit), "spike": float(spike)}
        self._watch: LentRecord = {
            "usual": {name: array("d", bytes(8 * features)) for name in ("mean", "variance", "count")},
            "drifted": array("d", bytes(40 * features))}

    @property
    def usual(self) -> array[float]:
        """What each feature's values usually are."""
        return self._watch["usual"]["mean"]

    def observe(self, values: Numbers) -> Change | None:
        """Take in rows of values, up to the first row that settles a change, and return that change if any."""
        values = flat(values)
        changed = array("I", bytes(4 * self._features))
        row = _cpu_backend().watch_changes(self._watch, values, self._alarm, changed)
        if row < 0:
            raise ValueError("values must be whole rows of features")
        if not row:
            return None
        return Change(row - 1, {feature: _KINDS[kind] for feature, kind in enumerate(changed) if kind})
