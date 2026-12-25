"""How noisy each feature is."""

from __future__ import annotations

from array import array
from ctypes import c_double
from typing import TYPE_CHECKING, Any

from .._callers import ShownArray
from .._credit._buffers import flat
from .._handles import Handle
from .._library_calls import choice, lend, quick, whole
from ._saved import Kept, settled

if TYPE_CHECKING:
    from .._types import Numbers


class NoiseEstimate(Kept):
    """Running means and variances of what reaches each feature, such as its prediction errors.

    It averages what it has seen so far and, once that is enough, forgets
    the oldest at `rate`. A value that is not a number is missing.
    """

    _KIND = "owned_noise"

    def __init__(self, features: int, *, rate: float = 0.01) -> None:
        if int(features) < 1 or not 0.0 < rate <= 1.0:
            raise ValueError("NoiseEstimate needs at least one feature and a rate in (0, 1]")
        self._hold(Handle(self._KIND, whole(int(features)), c_double(rate)))

    def __getstate__(self) -> dict[str, Any]:
        return {"rate": self.rate, "_cells": array("d", self._cells)}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self._hold(Handle(self._KIND, *lend(state["_cells"]), c_double(state["rate"]), how="over"))

    @property
    def rate(self) -> float:
        """How fast the oldest values are forgotten. At 0 none is."""
        return self._settings[0]

    @rate.setter
    def rate(self, value: float) -> None:
        if not 0.0 <= value <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        self._settings[0] = value

    def _part(self, number: int) -> array[float]:
        features = len(self._cells) // 3
        return ShownArray(array("d", self._cells[number * features:(number + 1) * features]), "copy it with [:] first")

    @property
    def mean(self) -> array[float]:
        """What each feature's values are on average."""
        return self._part(0)

    @property
    def variance(self) -> array[float]:
        """How far each feature's values stray from their mean, squared."""
        return self._part(1)

    @property
    def count(self) -> array[float]:
        """How many values each feature has had."""
        return self._part(2)

    def observe(self, values: Numbers) -> None:
        """Take in one or more rows of values, one value for each feature."""
        settled(quick("noise_observe")(*lend(self._cells), *lend(flat(values)), c_double(self.rate)),
                "values must be whole rows of features")

    def precision(self, *, floor: float = 1e-3, even: bool = True) -> array[float]:
        """How far to trust each feature's errors: one over its variance plus `floor`.

        With even=True the trusts average one, so that they say which features
        count more without changing how fast everything learns. They fit the
        `precision` of SuccessorPredictor.train_blocks() and SquaredError.
        """
        trust = array("f", bytes(4 * (len(self._cells) // 3)))
        settled(quick("noise_precision")(*lend(self._cells), c_double(floor), choice(even), *lend(trust)), "floor must be positive")
        return trust
