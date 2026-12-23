"""The arrays in which a mixture of experts lives, and the networks that keep what they learn there."""

from __future__ import annotations

from array import array
from ctypes import POINTER, Structure, byref, c_double, c_float, c_uint32, c_uint64
from typing import TYPE_CHECKING, Any, Final

from .._library_binding import lent
from .._library_calls import count, lend, quick
from .._live import as_view, live
from ..networks._resident import finished

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._network import MultilayerGLE
    from ..networks._dense_network import DenseNetwork

# What a layer learns, by the names of its attributes and of the library's parts.
_LEARNED: Final = ("weights", "bias", "backward_weights", "aligned_weights", "plasticity", "velocity", "second_moment")


class BindingRevision:
    """The latest change to any network of a mixture, which the networks note here."""

    __slots__ = ("mark", "__weakref__")

    def __init__(self) -> None:
        self.mark = 0


class LentNetwork(Structure):
    """`ElisaLearnLentNetwork`."""

    _fields_ = [("counts", POINTER(c_uint64)), ("count_length", c_uint64),
                ("cells", POINTER(c_float)), ("cell_length", c_uint64)]


class LentMixture(Structure):
    """`ElisaLearnMixture`."""

    _fields_ = [("router", LentNetwork), ("experts", LentNetwork),
                ("state", POINTER(c_double)), ("state_length", c_uint64),
                ("choices", POINTER(c_uint32)), ("choice_length", c_uint64),
                ("cells", POINTER(c_float)), ("cell_length", c_uint64)]


class MixtureArrays:
    """The seven arrays of a mixture, which its owner keeps and the library fills."""

    def __init__(self, router: DenseNetwork, experts: tuple[array[int], array[float]], kept: int, rows: int,
                 state: array[float] | None = None) -> None:
        self.router, (self.expert_counts, self.expert_cells) = router, experts
        lengths = array("Q", bytes(24))
        finished(quick("mixtures_room")(*lend(router._counts), *lend(self.expert_counts), c_uint64(kept), c_uint64(rows),
                                        *lend(lengths)))
        self.state = array("d", bytes(8 * lengths[0])) if state is None else state
        self.choices, self.cells = array("I", bytes(4 * lengths[1])), array("f", bytes(4 * lengths[2]))
        # As the functions of one mixture take them, and as those of a list of them do.
        self.lent = (*lend(router._counts), *lend(router._cells), *lend(self.expert_counts), *lend(self.expert_cells),
                     *lend(self.state), *lend(self.choices), *lend(self.cells))
        self.listed = LentMixture(LentNetwork(*lent(router._counts, c_uint64, "Q"), *lent(router._cells, c_float, "f")),
                                  LentNetwork(*lent(self.expert_counts, c_uint64, "Q"), *lent(self.expert_cells, c_float, "f")),
                                  *lent(self.state, c_double, "d"), *lent(self.choices, c_uint32, "I"), *lent(self.cells, c_float, "f"))
        self.room = rows, kept


def move_in(network: MultilayerGLE, native: DenseNetwork, clock: memoryview[Any], *, filled: bool = False) -> None:
    """Let a network keep what it learns in `native` from now on, and count Adam's steps in `clock`.

    Its layers' buffers become live views there. With filled=True the library has already put there what it learned.
    """
    for position, layer in enumerate(network._layers):
        views = {}
        for name in _LEARNED:
            own, values = native.part(position, name), getattr(layer, name)
            if len(own) and as_view(values).obj is not own.obj:
                if not filled:
                    own[:] = as_view(values if len(values) else array("f", bytes(4 * len(own))))
                views[name] = live(own)
        if not filled:
            native.part(position, "eta_scale")[0] = layer.eta_scale
        if views:
            layer._install_packed_views(views)
    if not filled:
        clock[0] = network._adam_steps
    network._adam_clock = clock


def listed(mixtures: Sequence[MixtureArrays]) -> tuple[Any, Any]:
    """A list of mixtures, as the library takes it. The arrays themselves are their owners' to keep."""
    return byref((LentMixture * len(mixtures))(*(mixture.listed for mixture in mixtures))), count(len(mixtures))
