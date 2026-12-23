"""Whether a representation has kept its neurons busy and different."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, NamedTuple

from .._layers import _cpu_backend
from ._objective import Block

if TYPE_CHECKING:
    from typing_extensions import Buffer


class Representation(NamedTuple):
    """What measure() found in a block of rates.

    dimensions is how many of its neurons' worth of directions the rates use,
    from one to the width. quiet_share is the share of neurons that hardly
    vary, and shared is the mean squared correlation between different neurons.
    """

    dimensions: float
    quiet_share: float
    shared: float


def measure(rates: Buffer, *, quiet: float = 0.01) -> Representation:
    """Measure a block of rates. A neuron whose standard deviation is below `quiet` counts as quiet."""
    block = Block(rates, {})
    found = array("d", bytes(24))
    if not _cpu_backend().measure_representation(block.rates, block.width, quiet, found):
        raise ValueError("rates must hold at least two rows")
    return Representation(*found)
