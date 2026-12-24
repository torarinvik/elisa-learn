"""Networks that the library runs again and again where it keeps them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._library_binding import explained
from .._layers import _latest_change
from .._owned import at_home
from ._dense_network import DenseNetwork, NetworkError
from ._native_fit import _extras

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._network import MultilayerGLE
    from .._owned import OwnedNetwork

# There is nothing to learn from, and gradients still wait for a step.
_UNANSWERED, _WAITING = 30, 51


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
        widths.append(layer.outputs)
        activations.append(layer.activation)
        extras.append(_extras(layer))
    if outputs is not None:
        widths[-1] = outputs
    return DenseNetwork._described(1, batch, widths, activations, extras, moments)


class Resident:
    """A CPU network with room for so many moments, as functions that run it again and again take it.

    The network stays its owner's, who may train it, load a checkpoint into it or give its layers other buffers.
    """

    def __init__(self, network: MultilayerGLE, moments: int = 0) -> None:
        self.network, self._moments = network, moments
        self._lent, self._seen = self.home.lent(), _latest_change[0]

    @property
    def home(self) -> OwnedNetwork:
        """The library's network, which has taken in whatever changed."""
        return at_home(self.network, self._moments)

    def lent(self) -> tuple[Any, ...]:
        """The counts and the cells as functions that `quick` finds take them."""
        if self._seen != _latest_change[0]:
            self._lent, self._seen = self.home.lent(), _latest_change[0]
        return self._lent

    def ran(self) -> None:
        """Note that the library has taken the network on, which counts its steps where the network does."""
        self.network._block_learner.continues = False

    def __getstate__(self) -> dict[str, Any]:
        """What a copy or a pickled one keeps. Its network moves into memory of its own again."""
        return {"network": self.network, "moments": self._moments}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["network"], state["moments"])  # type: ignore[misc]  # a copy starts out as a new one
