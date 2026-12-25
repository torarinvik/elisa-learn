"""Networks of models that the library has made or read from a file, for the Python objects that hold them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._library_calls import lend
from ._owned import OwnedNetwork, made

if TYPE_CHECKING:
    from array import array

    from ._network import MultilayerGLE

# Where a network's counts say how many rows and layers it has, and where its widths begin.
_ROWS, _LAYERS, _WIDTHS = 0, 1, 5


def rows_and_hidden(counts: array[int] | memoryview[int]) -> tuple[int, list[int]]:
    """How many rows a network takes at a time, and the widths of its hidden layers."""
    return counts[_ROWS], list(counts[_WIDTHS + 1:_WIDTHS + counts[_LAYERS]])


def network_like(counts: array[int] | memoryview[int], cells: array[float] | memoryview[float]) -> MultilayerGLE:
    """A network of its own that goes on from where the one in these arrays is."""
    from ._network import MultilayerGLE
    own = OwnedNetwork.adopted(made("own", *lend(counts), *lend(cells)))
    return MultilayerGLE(own._layers)
