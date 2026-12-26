"""Networks of models that the library has made or read from a file, for the Python objects that hold them."""

from __future__ import annotations

from array import array
from ctypes import c_char_p
from functools import partial
from os import fsencode
from typing import TYPE_CHECKING

from ._handles import done
from ._library_calls import choice, lend, quick, whole
from ._owned import OwnedNetwork, _Room, made

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._network import MultilayerGLE
    from ._types import FilePath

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


def saved_text(path: FilePath, *, listed: bool) -> array[int]:
    """The number of the network, or of the listed population, that a file holds as text, and how many networks these are."""
    found, why = array("Q", (0, 0)), array("B", bytes(256))
    status = quick("network_read")(c_char_p(fsencode(path)), choice(listed), *lend(found), *lend(why))
    if status:
        # A file that is missing or may not be read says so itself.
        with open(path, "rb"):
            done(status, refusal=f"{path}: {why.tobytes().split(bytes(1))[0].decode()}")
    return found


def saved_networks(path: FilePath) -> Iterable[MultilayerGLE]:
    """The networks of the population that a file holds as text."""
    number, count = saved_text(path, listed=True)
    return map(partial(_member, _Room(number)), range(count))


def _member(population: _Room, place: int) -> MultilayerGLE:
    from ._network import MultilayerGLE
    return MultilayerGLE._behind(made("part", whole(population.number), whole(place)))
