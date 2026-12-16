"""What `train_blocks(..., before_step=...)` hands its callback: a block whose gradient waits on the device.

Block learning sums a block's gradient on the device and then steps the
parameters along it. With `before_step`, the two happen in separate calls,
and the callback runs between them. It may read the gradient and what the
calibrated boundary keeps, and replace either, so that, for example, several
processes that each took part of a batch can add their gradients together
before any of them steps.
"""
from array import array
from collections import namedtuple
from functools import cache
from math import isfinite
from warnings import warn

# Where a block buffer lies: its address, how many FP32 values it holds, the stream or command queue that orders
# the work on it, how many values each network keeps there, and how many of those are the network's gradient.
BlockMemory = namedtuple("BlockMemory", "address values stream network_stride gradient_values")
# The moments at which a pause happens: after a block's gradient, after a Gauss-Newton probe's, and after the
# trust region's replay of a block.
_KINDS = ("gradient", "probe", "replay")


@cache
def _finite_checker():
    """Load the host scan only when a callback replaces a device buffer."""
    try:
        from .._cpu import finite_fp32_bits
    except ImportError:
        warn("BlockPause is validating FP32 values in Python. Build the CPU extension for native validation.",
             RuntimeWarning, stacklevel=3)
        return None
    return finite_fp32_bits


class BlockPause:
    """A block of every network, paused on the device before anything reads what it left.

    `kind` says what the block has just done: "gradient" when its gradient
    waits for the step, "probe" when a Gauss-Newton probe's gradient waits
    for the curvature, and "replay" when the trust region replayed it after
    its step. `block` counts the call's blocks from zero, `steps` is this
    block's length and `batch` its batch size.

    `losses` holds each network's mean squared failure over the block, one
    per network. Replace them, as a list of the same length, and the call
    goes on with those: they are what it returns and what the trust region
    compares.
    """

    def __init__(self, gpu, kind, block, steps, batch, losses):
        if kind not in _KINDS:
            raise ValueError(f"unknown pause {kind!r}")
        self._gpu = gpu
        self.kind, self.block, self.steps, self.batch = kind, block, steps, batch
        self.losses = list(losses)

    @property
    def networks(self):
        """How many networks the block trained: one for a MultilayerGLE, every network for a GLEPopulation."""
        return self._gpu.networks

    def gradient(self, network=0):
        """A network's gradient as the block left it: layer by layer, the weights' row by row, then the biases'."""
        return self._gpu.gradient(self._network(network))

    def set_gradient(self, values, network=0):
        """Replace a network's gradient, laid out as `gradient` gives it, for the step or the probe to use."""
        self._gpu.set_gradient(self._values(values, self._gpu.parameter_count, "gradient"), self._network(network))

    def calibration(self, network=0):
        """What a network keeps for the calibrated boundary: for each neuron, layer by layer, the running sum of
        products the gains are fitted from, then the sum of squares, then the gain the next block starts from."""
        return self._gpu.calibration(self._network(network))

    def set_calibration(self, values, network=0):
        """Replace what a network keeps for the calibrated boundary, laid out as `calibration` gives it."""
        self._gpu.set_calibration(self._values(values, 3 * self._gpu.neuron_count, "calibration"),
                                  self._network(network))

    @property
    def memory(self):
        """Where the block buffer lies on the device, as a BlockMemory, for code that reads or writes the gradient
        there itself, such as a library that adds gradients across GPUs. On Metal the address is memory the host
        shares; on CUDA and ROCm it is device memory, and `stream` orders work on it. It holds until the next block
        runs."""
        address, values, stream = self._gpu.block_memory()
        return BlockMemory(address, values, stream, self._gpu.block_stride, self._gpu.parameter_count)

    def _network(self, network):
        if type(network) is not int or not 0 <= network < self.networks:
            raise IndexError(f"network must lie from 0 below {self.networks}")
        return network

    @staticmethod
    def _values(values, count, name):
        """`values` as FP32, checked to hold `count` finite numbers."""
        packed = values if type(values) is array and values.typecode == "f" else array("f", values)
        if len(packed) != count:
            raise ValueError(f"{name} expects {count} values, not {len(packed)}")
        check = _finite_checker()
        finite = (check(memoryview(packed).cast("B").cast("I")) if check is not None
                  else all(isfinite(value) for value in packed))
        if not finite:
            raise ValueError(f"{name} must hold finite numbers")
        return packed


def paused(before_step, gpu, kind, block, steps, batch, losses):
    """The block's losses after `before_step`, where there is one, has seen the block paused as `kind`."""
    if before_step is None:
        return list(losses)
    pause = BlockPause(gpu, kind, block, steps, batch, losses)
    before_step(pause)
    reported = [float(loss) for loss in pause.losses]
    if len(reported) != gpu.networks or not all(isfinite(loss) for loss in reported):
        raise ValueError(f"before_step must leave losses holding {gpu.networks} finite numbers, one per network")
    return reported
