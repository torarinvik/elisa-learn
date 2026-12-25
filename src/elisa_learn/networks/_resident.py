"""Networks that the library runs again and again where it keeps them."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .._library_binding import explained
from .._layers import _latest_change
from .._owned import at_home
from ._dense_network import NetworkError

if TYPE_CHECKING:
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
