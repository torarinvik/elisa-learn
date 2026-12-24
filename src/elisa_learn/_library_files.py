"""Networks out of the library's files, for the Python objects that hold them."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._layers import _ACTIVATIONS
from ._owned import ADAM_STEPS, MOMENTS, STEPS, at_home

if TYPE_CHECKING:
    from array import array

    from ._network import MultilayerGLE

# Where a network's counts say how many rows and layers it has, and where its widths begin.
_ROWS, _LAYERS, _WIDTHS = 0, 1, 5


def rows_and_hidden(counts: array[int] | memoryview[int]) -> tuple[int, list[int]]:
    """How many rows a network takes at a time, and the widths of its hidden layers."""
    return counts[_ROWS], list(counts[_WIDTHS + 1:_WIDTHS + counts[_LAYERS]])


def take_over(network: MultilayerGLE, counts: array[int] | memoryview[int], cells: array[float] | memoryview[float],
              maker: str) -> None:
    """Give a network that `maker` made what a file says of one like it: all it has learned, and where it stands."""
    kinds = counts[_WIDTHS + counts[_LAYERS] + 1:]
    for layer, kind in zip(network._layers, kinds):
        if layer.activation != _ACTIVATIONS[kind]:
            layer.activation = _ACTIVATIONS[kind]
    home = at_home(network, counts[MOMENTS])
    if home.counts[:STEPS].tolist() != counts[:STEPS].tolist() or home.counts[MOMENTS:].tolist() != counts[MOMENTS:].tolist():
        raise ValueError(f"the file's network is not one that a {maker} makes")
    home._cells[:] = cells
    home.counts[STEPS], home.counts[ADAM_STEPS] = counts[STEPS], counts[ADAM_STEPS]
    home.show_scales()
