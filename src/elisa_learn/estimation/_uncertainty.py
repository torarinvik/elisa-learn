"""How uncertain each part of a system is, checked against how wrong it turns out to be."""

from __future__ import annotations

from array import array
from ctypes import c_double
from typing import TYPE_CHECKING

from .._callers import Closed
from .._credit._buffers import flat
from .._library_calls import lend, quick
from ._saved import named, settled

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing_extensions import Self

    from .._types import FilePath, Numbers

KINDS = ("state", "model", "sensor", "context", "forecast")


class Calibration(Closed):
    """Learns how far to believe a variance, from the errors that follow.

    A predicted variance should be the mean square of the errors to come.
    scale is what they were over what was predicted, and coverage is the
    share of errors within twice the calibrated standard deviation, which is
    0.95 for normal errors.
    """
    def __init__(self, *, rate: float = 0.02) -> None:
        self._cells = array("d", bytes(32))
        settled(quick("calibration_begin")(*lend(self._cells), c_double(rate)), "rate must be in (0, 1]")

    @property
    def scale(self) -> float:
        """What squared errors were over what was predicted."""
        return self._cells[0]

    @property
    def coverage(self) -> float:
        """The share of errors within twice the calibrated standard deviation."""
        return self._cells[1]

    @property
    def count(self) -> int:
        """How many errors there were."""
        return int(self._cells[2])

    @property
    def rate(self) -> float:
        """How fast old errors are forgotten."""
        return self._cells[3]

    def observe(self, variance: float, error: float) -> None:
        """Take in a variance that was predicted and the error that followed."""
        settled(quick("calibration_observe")(*lend(self._cells), c_double(variance), c_double(error)), "a predicted variance is positive")

    def save(self, path: FilePath) -> None:
        """Write a checkpoint to `path`, replacing the file only once it is complete."""
        settled(quick("calibration_save")(*lend(self._cells), named(path)))

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The calibration that `save` wrote, or a program in Elisa or C."""
        calibration = cls.__new__(cls)
        calibration._cells = array("d", bytes(32))
        settled(quick("calibration_load")(*lend(calibration._cells), named(path)))
        return calibration

    def calibrated(self, variance: float) -> float:
        """The variance that experience says a predicted one means."""
        return variance * self.scale


class UncertaintyReport:
    """One figure for each kind of uncertainty, each calibrated on its own.

    The kinds are the state of things now, the model of how they change, the
    sensors, the context one is in, and the forecast of what comes next.
    set() takes a variance, or an entropy for the context, and learned() what
    error followed it. precision() is how far to trust a kind, for whatever
    decides what to learn from and what is worth computing.
    """

    def __init__(self, *, rate: float = 0.02) -> None:
        self._calibrations = {kind: Calibration(rate=rate) for kind in KINDS}
        self._latest: dict[str, float | None] = dict.fromkeys(KINDS)

    def set(self, kind: str, variance: float) -> None:
        self._calibration(kind)
        self._latest[kind] = float(variance)

    def learned(self, kind: str, error: float) -> None:
        """Take in the error that followed the kind's latest variance."""
        calibration = self._calibration(kind)
        latest = self._latest[kind]
        if latest is None:
            raise ValueError(f"set the {kind} uncertainty before its error")
        calibration.observe(latest, error)

    def __getitem__(self, kind: str) -> float | None:
        """The kind's calibrated uncertainty, or None where none was set."""
        calibration, latest = self._calibration(kind), self._latest[kind]
        return None if latest is None else calibration.calibrated(latest)

    def precision(self, kind: str, *, floor: float = 1e-6) -> float | None:
        value = self[kind]
        return None if value is None else 1.0 / (value + floor)

    def report(self) -> dict[str, dict[str, float | None]]:
        """Every kind that was set, with its calibrated value, scale and coverage."""
        return {kind: dict(value=self[kind], scale=calibration.scale, coverage=calibration.coverage)
                for kind, calibration in self._calibrations.items() if self._latest[kind] is not None}

    def _calibration(self, kind: str) -> Calibration:
        try:
            return self._calibrations[kind]
        except KeyError:
            raise ValueError(f"uncertainty is one of {', '.join(KINDS)}") from None


def disagreement(predictions: Iterable[Numbers]) -> tuple[array[float], array[float]]:
    """The mean of several models' predictions and the variance between them, feature by feature.

    Models that learned from the same things agree where those things were
    seen often, so the variance shows what more learning could remove.
    """
    rows = [flat(prediction) for prediction in predictions]
    if len(rows) < 2 or len({len(row) for row in rows}) != 1 or not len(rows[0]):
        raise ValueError("disagreement takes equally long predictions of at least two models")
    joined = array("f")
    for row in rows:
        joined.extend(row)
    cells = array("d", bytes(24 * len(rows[0])))
    settled(quick("noise_observe")(*lend(cells), *lend(joined), c_double(0.0)))
    return cells[:len(rows[0])], cells[len(rows[0]):2 * len(rows[0])]
