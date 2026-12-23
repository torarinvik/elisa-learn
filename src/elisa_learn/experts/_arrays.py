"""The arrays in which a mixture of experts lives, and the networks that keep what they learn there."""

from __future__ import annotations

from array import array
from ctypes import POINTER, Structure, byref, c_double, c_float, c_uint32, c_uint64
from typing import TYPE_CHECKING, Any, Final

from .._layers import DenseGLE
from .._library_binding import explained, lent
from .._library_calls import count, lend, quick
from ..networks._dense_network import DenseNetwork, NetworkError
from ..networks._native_fit import _extras
from .._live import as_view, live

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._network import MultilayerGLE

# What a layer learns, by the names of its attributes and of the library's parts.
_LEARNED: Final = ("weights", "bias", "backward_weights", "aligned_weights", "plasticity", "velocity", "second_moment")
# There is nothing to learn from, and gradients still wait for a step.
_UNANSWERED, _WAITING = 30, 51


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


def finished(status: int) -> None:
    """Raise what a status other than zero means."""
    if status:
        if status in (_UNANSWERED, _WAITING):
            raise RuntimeError(explained(status))
        raise NetworkError(status, explained(status))


def moments_of(networks: Sequence[MultilayerGLE], wanted: int) -> int:
    """How many moments the library keeps for these networks: those descent needs, and those that a layer already has."""
    for network in networks:
        for layer in network._layers:
            wanted = max(wanted, 2 if len(layer.second_moment) else 1 if len(layer.velocity) else 0)
    return wanted


def described(network: MultilayerGLE, batch: int, moments: int, outputs: int | None = None) -> DenseNetwork:
    """A network at rest of the same shape, or with other outputs, in the library's layout."""
    network._validated_state()
    widths, activations, extras = [network._layers[0].inputs], [], []
    for layer in network._layers:
        if type(layer) is not DenseGLE:
            raise ValueError("a mixture takes networks whose layers are DenseGLE layers and none of their own kind")
        widths.append(layer.outputs)
        activations.append(layer.activation)
        extras.append(_extras(layer))
    if outputs is not None:
        widths[-1] = outputs
    return DenseNetwork._described(1, batch, widths, activations, extras, moments)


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
