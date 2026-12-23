"""Networks whose numbers lie in the library's arrays between its calls."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._layers import DenseGLE, _latest_change
from .._library_binding import explained
from .._library_calls import lend
from .._live import as_view, live
from ._dense_network import PARTS, DenseNetwork, NetworkError
from ._native_fit import _extras

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .._network import MultilayerGLE

# Which of the counts hold how many steps a network has taken, and Adam.
_STEPS, _ADAM_STEPS = 2, 3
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
        if type(layer) is not DenseGLE:
            raise ValueError("the library takes networks whose layers are DenseGLE layers and none of their own kind")
        widths.append(layer.outputs)
        activations.append(layer.activation)
        extras.append(_extras(layer))
    if outputs is not None:
        widths[-1] = outputs
    return DenseNetwork._described(1, batch, widths, activations, extras, moments)


class Resident:
    """A CPU network whose layers read and write the library's arrays in place, with room for so many moments.

    The network stays its owner's, who may train it, load a checkpoint into it or give its layers other buffers: lent()
    takes in what has changed since the library's latest call.
    """

    def __init__(self, network: MultilayerGLE, moments: int = 0) -> None:
        self.network, self._moments = network, moments
        self._move_in()

    def _move_in(self) -> None:
        network = self.network
        native = described(network, network._layers[0].batch, moments_of([network], self._moments))
        for position, layer in enumerate(network._layers):
            native.part(position, "eta_scale")[0] = layer.eta_scale
            views = {}
            for name in PARTS:
                own, values = native.part(position, name), getattr(layer, name)
                if name != "eta_scale" and len(own):
                    if len(values):
                        own[:] = as_view(values)
                    views[name] = live(own)
            layer._install_packed_views(views)
        self.native, self._lent = native, (*lend(native._counts), *lend(native._cells))
        self._seen = _latest_change[0]

    def lent(self) -> tuple[Any, ...]:
        """The counts and the cells as functions that `quick` finds take them."""
        network, latest = self.network, _latest_change[0]
        if latest != self._seen:
            if any(layer._revision > self._seen for layer in network._layers):
                self._move_in()
            self._seen = _latest_change[0]
        counts = self.native._counts
        counts[_STEPS], counts[_ADAM_STEPS] = network._steps, network._adam_steps
        return self._lent

    def ran(self) -> None:
        """Note how far the library has taken the network."""
        network, counts = self.network, self.native._counts
        network._steps, network._adam_steps = counts[_STEPS], counts[_ADAM_STEPS]
        network._block_learner.continues = False

    def __getstate__(self) -> dict[str, Any]:
        """What a copy or a pickled one keeps. Its network moves into arrays of its own again."""
        return {"network": self.network, "moments": self._moments}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__init__(state["network"], state["moments"])  # type: ignore[misc]  # a copy starts out as a new one
