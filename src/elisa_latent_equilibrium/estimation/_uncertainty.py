"""How uncertain each part of a system is, checked against how wrong it turns out to be."""

from __future__ import annotations

from array import array

from .._layers import _cpu_backend
from .._credit._buffers import flat

KINDS = ("state", "model", "sensor", "context", "forecast")


class Calibration:
    """Learns how far to believe a variance, from the errors that follow.

    A predicted variance should be the mean square of the errors to come.
    scale is what they were over what was predicted, and coverage is the
    share of errors within twice the calibrated standard deviation, which is
    0.95 for normal errors.
    """

    def __init__(self, *, rate: float = 0.02):
        if not 0.0 < rate <= 1.0:
            raise ValueError("rate must be in (0, 1]")
        self.rate = float(rate)
        self.scale, self.coverage, self.count = 1.0, 1.0, 0

    def observe(self, variance: float, error: float) -> None:
        """Take in a variance that was predicted and the error that followed."""
        if not variance > 0.0:
            raise ValueError("a predicted variance is positive")
        self.count += 1
        share = max(self.rate, 1.0 / (self.count + 1))
        within = error * error <= 4.0 * variance * self.scale
        self.coverage += max(self.rate, 1.0 / self.count) * (within - self.coverage)
        self.scale += share * (error * error / variance - self.scale)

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

    def __init__(self, *, rate: float = 0.02):
        self._calibrations = {kind: Calibration(rate=rate) for kind in KINDS}
        self._latest = dict.fromkeys(KINDS)

    def set(self, kind: str, variance: float) -> None:
        self._calibration(kind)
        self._latest[kind] = float(variance)

    def learned(self, kind: str, error: float) -> None:
        """Take in the error that followed the kind's latest variance."""
        calibration = self._calibration(kind)
        if self._latest[kind] is None:
            raise ValueError(f"set the {kind} uncertainty before its error")
        calibration.observe(self._latest[kind], error)

    def __getitem__(self, kind: str) -> float | None:
        """The kind's calibrated uncertainty, or None where none was set."""
        calibration, latest = self._calibration(kind), self._latest[kind]
        return None if latest is None else calibration.calibrated(latest)

    def precision(self, kind: str, *, floor: float = 1e-6) -> float | None:
        value = self[kind]
        return None if value is None else 1.0 / (value + floor)

    def report(self) -> dict:
        """Every kind that was set, with its calibrated value, scale and coverage."""
        return {kind: dict(value=self[kind], scale=calibration.scale, coverage=calibration.coverage)
                for kind, calibration in self._calibrations.items() if self._latest[kind] is not None}

    def _calibration(self, kind):
        try:
            return self._calibrations[kind]
        except KeyError:
            raise ValueError(f"uncertainty is one of {', '.join(KINDS)}") from None


def disagreement(predictions) -> tuple[array, array]:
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
    running = {name: array("d", bytes(8 * len(rows[0]))) for name in ("mean", "variance", "count")}
    _cpu_backend().follow_averages(running, joined, 0.0)
    return running["mean"], running["variance"]
