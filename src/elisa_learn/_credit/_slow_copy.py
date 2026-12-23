"""A copy of a network that follows it slowly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._arguments import _finite_fp32
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from .._network import MultilayerGLE
    from .._types import LayerRecord


class SlowCopy:
    """A copy of a CPU network whose weights move a little of the way to the network's each time it follows.

    Its rates make steady targets for what the network learns to predict.
    rate is the share of the way that one follow() goes.
    """

    def __init__(self, network: MultilayerGLE, *, rate: float = 0.01) -> None:
        if network.device != "cpu":
            raise ValueError("SlowCopy follows a CPU network")
        self.rate: float = _finite_fp32(rate, "rate")
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        self._source = network
        self.network: MultilayerGLE = network.with_batch(network._layers[0].batch)

    def follow(self) -> None:
        """Move every weight and bias of the copy toward the network's."""
        if not _cpu_backend().follow_network(_lent(self.network), _lent(self._source), self.rate):
            raise ValueError("the network's layers must keep the shape they had when the copy was made")


def _lent(network: MultilayerGLE) -> list[LayerRecord]:
    """A network's layers as a native call borrows them, for whatever time step they were lent before."""
    bound = network._bound
    return network._cpu_bindings(1.0 if bound is None else bound.dt, defer_models=True)[0]
