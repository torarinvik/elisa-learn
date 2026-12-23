"""The Gauss-Newton step of block learning: each network's curvature, and the step it gives every network.

A probe is a block's exact reverse run on random unit output errors in
place of the real ones. Its gradient G for a layer, with the biases as one
more input, satisfies E[vec(G) vec(G)^T] = J^T J, the Gauss-Newton matrix
of the block's outputs in that layer's parameters. Each network keeps
running means of G G^T and G^T G, and its step for a layer is
s (L + d s/n I)^-1 G (R + d s/m I)^-1, with s the factors' common trace and
d the damping.

A backend that keeps the matrices on its device takes the products there, in
single precision. Under a damping floor too small for that, and on a backend
without the kernels, the library takes them on the processor in double
precision.
"""

from __future__ import annotations

from array import array
from ctypes import POINTER, c_double, c_int32, c_size_t, c_uint32, c_uint64
from functools import cached_property, lru_cache
from typing import TYPE_CHECKING, Final

from .._layers import _cpu_backend
from .._library_binding import explained, functions, lent
from ..networks._dense_network import (
    _CELLS,
    _COUNTS,
    _REALS,
    _frames,
    _reals,
    described_counts,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from typing_extensions import Buffer

    from .._types import Floats
    from ._gpu import GPUTraining

# The damping's range under the trust region.
_LEAST_DAMPING, _MOST_DAMPING = 1e-8, 1e4
# The moves of the device's Gauss-Newton step, as the backend's `NewtonLayout::Action` numbers them: a half fold and a
# half step take their wide layers' products with half-precision operands on CUDA and ROCm; Metal takes them as a fold
# and a step.
_HOLD, _FOLD, _STEP, _HALF_STEP, _HALF_FOLD = 0, 1, 2, 3, 4
# The fold and the step to take for each matrix precision of a span's products, as the block settings number them.
_FOLD_OF_PRECISION = {0: _FOLD, 1: _HALF_FOLD, 2: _HALF_FOLD}
_STEP_OF_PRECISION = {0: _STEP, 1: _HALF_STEP, 2: _HALF_STEP}
# The least damping floor under which the device takes the products: its factors are single precision, and a
# smaller damping would not cover their rounding.
DEVICE_DAMPING_FLOOR = 1e-3
# The most diagonal blocks a factor kept block-diagonal splits into, the backend's `NewtonBlocks::MOST`, and the
# values a layer's solver reports take, its `NewtonStatuses::A_LAYER`: four runs of one report a block.
_MOST_BLOCKS = 16
_REPORTS_A_LAYER = 4 * _MOST_BLOCKS
_UNSOLVED: Final = 20
_SIGNATURES: Final = {"fold": (*_COUNTS, *_REALS, *_CELLS, c_double, c_uint32),
                      "invert": (*_COUNTS, *_REALS, *_REALS, c_double, c_double, c_uint32),
                      "divide": (*_COUNTS, *_REALS, *_CELLS, *_CELLS, c_double)}


@lru_cache(maxsize=1)
def _steps() -> dict[str, Callable[..., int]]:
    return functions("curvature_", _SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _count() -> Callable[..., int]:
    return functions("curvature_", {"values": (POINTER(c_uint64), c_size_t)}, c_uint64)["values"]


def _call(name: str, *arguments: object) -> None:
    """Take one of the library's steps of a curvature on the processor."""
    status = _steps()[name](*arguments)
    if status == _UNSOLVED:
        raise ArithmeticError("Cannot invert the damped curvature of a network")
    if status:
        raise ValueError(explained(status))


class Curvature:
    """One network's Kronecker-factored Gauss-Newton matrix for each layer, estimated from probes.

    The damping, relative to the mean curvature, never falls below
    `damping_floor`, and a layer's step whose root mean square exceeds
    `step_bound` is scaled down to it. With a positive `block`, each factor
    keeps its diagonal blocks of about that many rows alone and zeroes
    elsewhere, and the step inverts it block by block. The factors are
    inverted anew after the first probe and after every `invert_every`th
    probe from it, and after every change of damping; the steps between
    keep the inverses taken last.
    """

    def __init__(self, shapes: Sequence[tuple[int, int]], damping: float, decay: float, damping_floor: float = 0.0,
                 step_bound: float | None = None, block: int = 0, invert_every: int = 1) -> None:
        self.shapes, self.block, self.invert_every = shapes, block, invert_every
        self.damping_floor, self.step_bound = damping_floor, step_bound
        self.damping, self.decay, self.probes, self._damping_changes = max(damping, damping_floor), decay, 0, 0

    @cached_property
    def counts(self) -> array[int]:
        """The network as the library describes it. The curvature is the same for every batch and activation."""
        outputs, inputs = zip(*self.shapes)
        return described_counts(1, [inputs[0], *outputs], [0] * len(outputs))

    # Training on a device needs only the shapes and the damping. The host has factors from its first probe, or once
    # they are looked at.
    @cached_property
    def factors(self) -> memoryview[float]:
        """Every layer's two factors, in double precision: over its neurons, and over its inputs and the bias."""
        return memoryview(array("d", bytes(8 * self.values)))

    @cached_property
    def values(self) -> int:
        """How many numbers the factors take."""
        return _count()(*lent(self.counts, c_uint64, "Q"))

    @property
    def left(self) -> list[memoryview[float]]:
        """Each layer's factor over its neurons."""
        return self._matrices()[::2]

    @property
    def right(self) -> list[memoryview[float]]:
        """Each layer's factor over its inputs and the bias."""
        return self._matrices()[1::2]

    def _matrices(self) -> list[memoryview[float]]:
        found, first = [], 0
        for size in _sizes(self.shapes):
            found.append(self.factors[first:first + size * size].cast("B").cast("d", (size, size)))
            first += size * size
        return found

    @property
    def version(self) -> int:
        """Counts the changes of the factors and the damping, so that factors read from a device are kept between
        them."""
        return self.probes + self._damping_changes

    @property
    def inversions(self) -> int:
        """Counts the changes after which the factors are inverted anew: the first probe and every invert_every-th
        probe from it, and every change of damping. Inverted factors are kept between them."""
        return -(-self.probes // self.invert_every) + self._damping_changes

    @property
    def correction(self) -> float:
        """The share of their final weight that the factors' running means have."""
        return 1 - self.decay ** self.probes

    def probe(self, gradient: Buffer) -> None:
        """Take one probe's gradient into the factors."""
        self.probes += 1
        _call("fold", *lent(self.counts, c_uint64, "Q"), *_reals(self.factors), *_frames(gradient), self.decay, self.block)

    def precondition(self, gradient: Floats) -> array[float]:
        """The damped Gauss-Newton step for every parameter, in the order the gradient lists them."""
        return self._alone.steps([gradient])[0]

    @cached_property
    def _alone(self) -> Preconditioner:
        """The step of this network alone."""
        return Preconditioner([self])

    def kept(self) -> None:
        """A step lowered its block's loss: trust the curvature more, down to the floor."""
        self._damped(max(self.damping / 2, self.damping_floor, _LEAST_DAMPING))

    def refused(self) -> None:
        """A step raised its block's loss: trust the curvature less."""
        self._damped(min(self.damping * 4, _MOST_DAMPING))

    def _damped(self, damping: float) -> None:
        """Take a new damping."""
        if damping != self.damping:
            self.damping = damping
            self._damping_changes += 1


def _sizes(shapes: Iterable[tuple[int, int]]) -> list[int]:
    """The rows of every layer's two factors."""
    return [size for outputs, inputs in shapes for size in (outputs, inputs + 1)]


class Preconditioner:
    """Every network's damped Gauss-Newton step, taken by the library on the processor in double precision.

    The networks share their layers' shapes, their step bound and how often
    their factors are inverted. The inverted factors are kept until a
    network's curvature counts an inversion more.
    """

    def __init__(self, curvatures: Sequence[Curvature]) -> None:
        self.curvatures = curvatures
        # The curvatures' counts of inversions when their factors were last inverted.
        self._inverted_at: list[int] | None = None
        # Every network's gradient from the last block, kept for the step.
        self._held: list[array[float]] = []

    @cached_property
    def values(self) -> array[float]:
        """Each network's damping, its factors, which the curvatures share, and their inverses, as the library's
        block learner keeps them where a device has the rest."""
        count = self.curvatures[0].values
        values = array("d", bytes(8 * len(self.curvatures) * (1 + 2 * count)))
        for network, curvature in enumerate(self.curvatures):
            first = network * (1 + 2 * count) + 1
            memoryview(values)[first:first + count] = curvature.factors
            curvature.factors = memoryview(values)[first:first + count]  # type: ignore[assignment]  # they are FP64
        return values

    def _inverses(self, network: int) -> memoryview[float]:
        count = self.curvatures[0].values
        last = (network + 1) * (1 + 2 * count)
        return memoryview(self.values)[last - count:last]  # type: ignore[return-value]  # its values are FP64

    def hold(self, gpu: GPUTraining) -> None:
        """Keep every network's gradient from the last block for the step."""
        self._held = [gpu.gradient(network) for network in range(gpu.networks)]

    def probe(self, gpu: GPUTraining, products: int = 0) -> None:
        """Take every network's gradient, as a probe left it, into its curvature. The host takes the products in
        double precision whatever `products`, the precision a span's products take."""
        for network, curvature in enumerate(self.curvatures):
            curvature.probe(gpu.gradient(network))

    def step(self, gpu: GPUTraining, products: int = 0) -> None:
        """Replace every network's gradient on the device by the step of the gradient held. The host takes the
        products in double precision whatever `products`, the precision a span's products take."""
        for network, step in enumerate(self.steps(self._held)):
            gpu.set_gradient(step, network)

    def refresh(self, gpu: GPUTraining) -> None:
        """Bring the curvatures' factors up to date; the host's always are."""

    def steps(self, gradients: Sequence[Floats]) -> list[array[float]]:
        """Each network's step for every parameter, in the order its gradient lists them."""
        found = []
        for network, (curvature, gradient) in enumerate(zip(self.curvatures, gradients)):
            inverses, step = self._inverses(network), array("f", bytes(4 * len(gradient)))
            if self.stale:
                _call("invert", *lent(curvature.counts, c_uint64, "Q"), *_reals(curvature.factors), *_reals(inverses),
                      curvature.damping, curvature.correction, curvature.block)
            _call("divide", *lent(curvature.counts, c_uint64, "Q"), *_reals(inverses), *_frames(gradient), *_frames(step),
                  curvature.step_bound or 0.0)
            found.append(step)
        self._inverted_at = self._inversions()
        return found

    @property
    def stale(self) -> bool:
        """Whether a curvature counted an inversion since its factors were last inverted."""
        return self._inversions() != self._inverted_at

    def drawn(self, probes: int, inverted: bool) -> None:
        """Count `probes` probes that a call drew and folded on its own, and take the inverses it left after them as
        current where `inverted`, and else as stale, whatever the counts say."""
        for curvature in self.curvatures:
            curvature.probes += probes
        self._inverted_at = self._inversions() if inverted else None

    def _inversions(self) -> list[int]:
        """Every curvature's count of inversions."""
        return [each.inversions for each in self.curvatures]


class DevicePreconditioner(Preconditioner):
    """Every network's damped Gauss-Newton step, its products taken on the device.

    The device keeps each network's matrices a stride apart: every layer's
    two factors, then their damped inverses in the same order, then what
    the step and the device's solver work in. It folds the probes into the
    factors itself. Where a network's curvature counted an inversion since
    the last, the inverses are taken anew on the device, in single
    precision: a block of threads inverts each narrow factor and
    the device's solver each wide one. Where a damped factor proves not
    positive definite in single precision, the device inverts the network's
    factors anew with every diagonal value raised by a share of itself that
    covers the rounding over the factor's rows, and again with eight times
    that share while the solver still refuses them, a few times at most;
    where that fails too, the host reads the network's factors and writes
    their inverses instead. A network's next inversion starts at the share
    its last one needed, and one share lower where its first attempt
    sufficed. `covers` reads which share each network's last
    inversion took. The curvatures' factors are the device's as of the last
    `refresh`.
    """

    def __init__(self, curvatures: Sequence[Curvature]) -> None:
        super().__init__(curvatures)
        shapes = curvatures[0].shapes
        self._factor_sizes = array("I", _sizes(shapes))
        self._factors = sum(size * size for size in self._factor_sizes)
        # A layer's two working matrices, its step's summed squares and a trace, and the solver's reports; and the
        # network's cover, just before its reports.
        self._reports = _REPORTS_A_LAYER * len(shapes)
        self._stride = 2 * self._factors + 1 + sum(2 * (inputs + 1) * outputs + 2 + _REPORTS_A_LAYER
                                                   for outputs, inputs in shapes)
        # The curvatures' versions when their factors were last read from the device.
        self._read: list[int | None] = [None] * len(curvatures)

    def hold(self, gpu: GPUTraining) -> None:
        gpu.newton(_HOLD)

    def probe(self, gpu: GPUTraining, products: int = 0) -> None:
        for curvature in self.curvatures:
            curvature.probes += 1
        gpu.newton(_FOLD_OF_PRECISION[products], self.curvatures[0].decay, self.curvatures[0].block)

    def step(self, gpu: GPUTraining, products: int = 0) -> None:
        if self.stale:
            self.invert(gpu)
        gpu.newton(_STEP_OF_PRECISION[products], self.curvatures[0].step_bound or 0.0, self.curvatures[0].block)

    def invert(self, gpu: GPUTraining) -> None:
        """Take every network's inverses anew, on the device and, where it refuses a network's, on the host."""
        refused = [network for network, each in enumerate(self.curvatures)
                   if not gpu.invert_curvature(network, each.damping, each.correction, each.block)]
        self._recover(gpu, refused)
        self._inverted_at = self._inversions()

    def refresh(self, gpu: GPUTraining) -> None:
        """Take each network's factors from the device where they changed since they were last taken."""
        for network, curvature in enumerate(self.curvatures):
            if self._read[network] != curvature.version:
                curvature.factors[:] = memoryview(array("d", self._factors_of(gpu, network)))
                self._read[network] = curvature.version

    def covers(self, gpu: GPUTraining) -> list[float]:
        """The share of itself by which every diagonal value of a damped factor of n rows was raised, times n, when
        the device last inverted each network's factors: zero where the solver took them as they were, and the last
        share tried where the host inverted them."""
        cover = array("f", [0.0])
        found = []
        for network in range(len(self.curvatures)):
            gpu.read_curvature(cover, (network + 1) * self._stride - self._reports - 1)
            found.append(float(cover[0]))
        return found

    def _factors_of(self, gpu: GPUTraining, network: int) -> array[float]:
        values = array("f", bytes(4 * self._factors))
        gpu.read_curvature(values, network * self._stride)
        return values

    def _recover(self, gpu: GPUTraining, networks: Sequence[int]) -> None:
        """Invert the factors of `networks` on the host, and write none of the inverses back before all are found."""
        solved = [self._factors_of(gpu, network) for network in networks]
        for network, values in zip(networks, solved):
            curvature = self.curvatures[network]
            if not _cpu_backend().invert_curvature(values, self._factor_sizes, curvature.block, curvature.damping,
                                                   curvature.correction):
                raise ArithmeticError(f"Cannot invert the damped curvature of network {network}")
        for network, values in zip(networks, solved):
            gpu.write_curvature(values, network * self._stride + self._factors)


def preconditioner_for(curvatures: Sequence[Curvature], gpu: GPUTraining, on_device: bool = True) -> Preconditioner:
    """The steps of networks on `gpu`: on the device, inverses included, where `on_device` allows it, the backend
    keeps the matrices there and the damping never falls under the least the device's precision covers; else on
    the host."""
    kept_there = on_device and gpu.keeps_curvature and curvatures[0].damping_floor >= gpu.least_damping_floor
    return DevicePreconditioner(curvatures) if kept_there else Preconditioner(curvatures)
