"""A copy of a network that follows it slowly."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._arguments import _finite_fp32
from .._library_calls import quick, real
from .._owned import at_home

if TYPE_CHECKING:
    from .._network import MultilayerGLE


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
        if quick("credit_follow")(*at_home(self.network).lent(), *at_home(self._source).lent(), real(self.rate)):
            raise ValueError("the network's layers must keep the shape they had when the copy was made")
