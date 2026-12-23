"""What `train_blocks(..., before_step=...)` hands its callback: a block whose gradient waits on the device.

Block learning sums a block's gradient on the device and then steps the
parameters along it. With `before_step`, the two happen in separate calls,
and the callback runs between them. It may read the gradient and what the
calibrated boundary keeps, and replace either, so that, for example, several
processes that each took part of a batch can add their gradients together
before any of them steps.
"""

from __future__ import annotations

from array import array
from functools import cache
from math import isfinite
from typing import TYPE_CHECKING, Literal, NamedTuple
from threading import Lock
from warnings import warn

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from typing_extensions import Self

    from .._types import BeforeStep
    from ._gpu import GPUTraining

    PauseKind = Literal["gradient", "probe", "replay"]

# The moments at which a pause happens: after a block's gradient, after a Gauss-Newton probe's, and after the
# trust region's replay of a block.
_KINDS = ("gradient", "probe", "replay")


class BlockMemory(NamedTuple):
    """Where a block buffer lies: its address, how many FP32 values it holds, the stream or command queue that orders
    the work on it, how many values each network keeps there, and how many of those are the network's gradient."""

    address: int
    values: int
    stream: int
    network_stride: int
    gradient_values: int


@cache
def _finite_checker() -> Callable[[memoryview[int]], bool] | None:
    """Load the host scan only when a callback replaces a device buffer."""
    try:
        from .._cpu import finite_fp32_bits
    except ImportError:
        warn("BlockPause is validating FP32 values in Python. Build the CPU extension for native validation.",
             RuntimeWarning, stacklevel=3)
        return None
    return finite_fp32_bits


class _BlockAccess:
    """All aliases of a pause borrow the device for the same callback."""

    __slots__ = ("_gpu", "_lock")

    def __init__(self, gpu: GPUTraining) -> None:
        self._gpu: GPUTraining | None = gpu
        self._lock = Lock()

    def __deepcopy__(self, memo: object) -> Self:
        return self

    def __enter__(self) -> GPUTraining:
        self._lock.acquire()
        if self._gpu is None:
            self._lock.release()
            raise RuntimeError("device access is only available during before_step")
        return self._gpu

    def __exit__(self, *exc: object) -> None:
        self._lock.release()

    def close(self) -> None:
        with self._lock:
            self._gpu = None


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
    block: int
    steps: int
    batch: int

    def __init__(self, gpu: GPUTraining, kind: PauseKind, block: int, steps: int, batch: int,
                 losses: Iterable[float]) -> None:
        if kind not in _KINDS:
            raise ValueError(f"unknown pause {kind!r}")
        self._access = _BlockAccess(gpu)
        self._networks = gpu.networks
        self.kind, self.block, self.steps, self.batch = kind, block, steps, batch
        self.losses: list[float] = list(losses)

    @property
    def networks(self) -> int:
        """How many networks the block trained: one for a MultilayerGLE, every network for a GLEPopulation."""
        return self._networks

    def gradient(self, network: int = 0) -> array[float]:
        """A network's gradient as the block left it: layer by layer, the weights' row by row, then the biases'."""
        with self._access as gpu:
            return gpu.gradient(self._network(network))

    def set_gradient(self, values: Iterable[float], network: int = 0) -> None:
        """Replace a network's gradient, laid out as `gradient` gives it, for the step or the probe to use."""
        with self._access as gpu:
            count = gpu.parameter_count
        # Iteration can run user code. Recheck the borrow after conversion.
        packed = self._values(values, count, "gradient")
        with self._access as gpu:
            gpu.set_gradient(packed, self._network(network))

    def calibration(self, network: int = 0) -> array[float]:
        """What a network keeps for the calibrated boundary: for each neuron, layer by layer, the running sum of
        products the gains are fitted from, then the sum of squares, then the gain the next block starts from."""
        with self._access as gpu:
            return gpu.calibration(self._network(network))

    def set_calibration(self, values: Iterable[float], network: int = 0) -> None:
        """Replace what a network keeps for the calibrated boundary, laid out as `calibration` gives it."""
        with self._access as gpu:
            count = 3 * gpu.neuron_count
        packed = self._values(values, count, "calibration")
        with self._access as gpu:
            gpu.set_calibration(packed, self._network(network))

    @property
    def memory(self) -> BlockMemory:
        """Where the block buffer lies on the device, as a BlockMemory, for code that reads or writes the gradient
        there itself, such as a library that adds gradients across GPUs. On Metal the address is memory the host
        shares; on CUDA and ROCm it is device memory, and `stream` orders work on it. It holds until the next block
        runs."""
        with self._access as gpu:
            address, values, stream = gpu.block_memory()
            return BlockMemory(address, values, stream, gpu.block_stride, gpu.parameter_count)

    def _network(self, network: int) -> int:
        if type(network) is not int or not 0 <= network < self.networks:
            raise IndexError(f"network must lie from 0 below {self.networks}")
        return network

    @staticmethod
    def _values(values: Iterable[float], count: int, name: str) -> array[float]:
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


def paused(before_step: BeforeStep | None, gpu: GPUTraining, kind: PauseKind, block: int, steps: int, batch: int,
           losses: Iterable[float]) -> list[float]:
    """The block's losses after `before_step`, where there is one, has seen the block paused as `kind`."""
    if before_step is None:
        return list(losses)
    pause = BlockPause(gpu, kind, block, steps, batch, losses)
    try:
        before_step(pause)
    finally:
        pause._access.close()
    reported = [float(loss) for loss in pause.losses]
    if len(reported) != gpu.networks or not all(isfinite(loss) for loss in reported):
        raise ValueError(f"before_step must leave losses holding {gpu.networks} finite numbers, one per network")
    return reported
