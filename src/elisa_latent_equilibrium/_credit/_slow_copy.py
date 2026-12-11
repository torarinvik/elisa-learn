"""A copy of a network that follows it slowly."""

from .._arguments import _finite_fp32
from .._layers import _cpu_backend


class SlowCopy:
    """A copy of a CPU network whose weights move a little of the way to the network's each time it follows.

    Its rates make steady targets for what the network learns to predict.
    rate is the share of the way that one follow() goes.
    """

    def __init__(self, network, *, rate=0.01):
        if network.device != "cpu":
            raise ValueError("SlowCopy follows a CPU network")
        self.rate = _finite_fp32(rate, "rate")
        if not 0.0 <= self.rate <= 1.0:
            raise ValueError("rate must be in [0, 1]")
        self._source = network
        self.network = network.with_batch(network._layers[0].batch)

    def follow(self):
        """Move every weight and bias of the copy toward the network's."""
        blend = _cpu_backend().blend
        for own, source in zip(self.network._layers, self._source._layers):
            for mine, other in ((own.weights, source.weights), (own.bias, source.bias)):
                if not blend(mine, other, self.rate):
                    raise ValueError("the network's layers must keep the shape they had when the copy was made")
