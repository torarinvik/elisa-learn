"""The mean and variance of several estimates of one state."""

from __future__ import annotations

from array import array
from itertools import chain
from typing import TYPE_CHECKING

from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Sequence

    Rows = Sequence[tuple[float, ...]]


def pooled(means: Rows, variances: Rows, weights: array[float]) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """The mean and variance of estimates, one row each, that count by `weights`. The rows' own variances add to it."""
    width = min(map(len, means))
    if not width:
        return (), ()
    mean, variance = array("d", bytes(8 * width)), array("d", bytes(8 * width))
    if not _cpu_backend().pool_beliefs(array("d", chain.from_iterable(means)), array("d", chain.from_iterable(variances)),
                                       weights, mean, variance):
        raise ValueError("estimates of one state have one size")
    # Estimators that give no variance have none together either.
    return tuple(mean), () if variances and not any(variances) else tuple(variance)
