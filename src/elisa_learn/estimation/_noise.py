"""How noisy each feature is."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._layers import _cpu_backend
from .._credit._buffers import flat

if TYPE_CHECKING:
    from .._types import LentRecord, Numbers


class NoiseEstimate:
    """Running means and variances of what reaches each feature, such as its prediction errors.

    It averages what it has seen so far and, once that is enough, forgets
    the oldest at `rate`. A value that is not a number is missing.
    """

    def __init__(self, features: int, *, rate: float = 0.01) -> None:
        if int(features) < 1 or not 0.0 < rate <= 1.0:
            raise ValueError("NoiseEstimate needs at least one feature and a rate in (0, 1]")
        self.rate: float = float(rate)
        self._running: LentRecord = {name: array("d", bytes(8 * int(features))) for name in ("mean", "variance", "count")}

    @property
    def mean(self) -> array[float]:
        return self._running["mean"]

    @property
    def variance(self) -> array[float]:
        return self._running["variance"]

    @property
    def count(self) -> array[float]:
        """How many values each feature has had."""
        return self._running["count"]

    def observe(self, values: Numbers) -> None:
        """Take in one or more rows of values, one value for each feature."""
        if not _cpu_backend().follow_averages(self._running, flat(values), self.rate):
            raise ValueError("values must be whole rows of features")

    def precision(self, *, floor: float = 1e-3, even: bool = True) -> array[float]:
        """How far to trust each feature's errors: one over its variance plus `floor`.

        With even=True the trusts average one, so that they say which features
        count more without changing how fast everything learns. They fit the
        `precision` of SuccessorPredictor.train_blocks() and SquaredError.
        """
        trust = array("f", bytes(4 * len(self.variance)))
        if not _cpu_backend().feature_precision(self.variance, float(floor), bool(even), trust):
            raise ValueError("floor must be positive")
        return trust
