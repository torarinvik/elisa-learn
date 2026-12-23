"""What a learned representation should be like."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from .._arguments import _finite_fp32
from .._layers import _cpu_backend, _shuffle_state
from ._objective import Objective, PairedObjective
from ._outcomes import _positive

if TYPE_CHECKING:
    from types import ModuleType

    from typing_extensions import Buffer

    from .._types import Floats, Seed
    from ._objective import Block

_NO_ORDER = array("I")


class VarianceFloor(Objective):
    """Every neuron should vary: its standard deviation over the block should reach `floor`.

    Together with Decorrelation, it keeps a network that learns its own
    targets from collapsing to the same answer for everything.
    """

    def __init__(self, weight: float = 1.0, *, floor: float = 1.0) -> None:
        super().__init__(weight)
        self.floor: float = _positive(floor, "floor")

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.variance_signals(block.rates, block.width, self.floor, weight, signals)


class Decorrelation(Objective):
    """Different neurons should say different things: their covariances should be zero.

    group compares the neurons only within random groups of that many, drawn
    anew for each block, so that a wide layer costs far less.
    """

    def __init__(self, weight: float = 1.0, *, group: int | None = None, seed: Seed = 0) -> None:
        super().__init__(weight)
        self.group: int = 0 if group is None else int(group)
        if group is not None and self.group < 2:
            raise ValueError("a group has at least two neurons")
        if type(seed) is int:
            self._state = _shuffle_state(seed)
        else:
            # Preserve Python's other seed formats, including integer subclasses.
            self._state = array("I", Random(seed).getstate()[1])
        self._permutation = array("I")

    def _order(self, width: int) -> array[int]:
        if not 0 < self.group < width:
            return _NO_ORDER
        if len(self._permutation) != width:
            self._permutation = array("I", [0]) * width
        return self._permutation

    def add_blocks(self, rates: Buffer, signals: Buffer, losses: Buffer) -> None:
        """Accumulate independent blocks of shape (blocks, rows, width) in order.

        Supply separate contiguous FP32 rates and writable FP32 signals, and
        a writable FP64 vector for the unweighted loss of each block. Each
        block has its own mean, covariance and, when grouped, permutation.
        """
        source, output, report = memoryview(rates), memoryview(signals), memoryview(losses)
        if source.ndim != 3 or source.shape is None or report.shape != (source.shape[0],):
            raise ValueError("expected (blocks, rows, width) rates and one loss per block")
        if source.format != "f" or output.format != "f" or report.format != "d":
            raise TypeError("expected FP32 rates and signals and FP64 losses")
        if not (source.c_contiguous and output.c_contiguous and report.c_contiguous):
            raise ValueError("blocks require contiguous buffers")
        if output.readonly or report.readonly:
            raise TypeError("signals and losses must be writable")
        if source.obj is output.obj or source.obj is report.obj or output.obj is report.obj:
            raise ValueError("use separate buffers for rates, signals and losses")
        blocks, rows, width = source.shape
        if not blocks or rows < 2 or not width or source.nbytes != output.nbytes:
            raise ValueError("expected nonempty blocks with at least two rows and matching signals")
        if not _cpu_backend().decorrelate_blocks(
                source.cast("B").cast("f"), width, self._state, self.group, self._order(width),
                self.weight, output.cast("B").cast("f"), report):
            raise ValueError("invalid decorrelation block or shuffle state")

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        order = self._order(block.width)
        if order:
            return backend.sampled_decorrelation(block.rates, block.width, self._state, self.group,
                                                 order, weight, signals)
        return backend.decorrelation_signals(block.rates, block.width, _NO_ORDER, self.group, weight, signals)


class Sparsity(Objective):
    """Rates should be small unless they are needed."""

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.sparsity_signals(block.rates, block.width, weight, signals)


class Invariance(PairedObjective):
    """Two views of the same thing should look the same: the two halves of each step's batch."""

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.invariance_steps(block.rates, block.width, block.batch, weight, signals)


class _Alike(PairedObjective):
    def __init__(self, weight: float = 1.0, *, margin: float) -> None:
        super().__init__(weight)
        self.margin: float = _finite_fp32(margin, "margin")


class DistanceContrast(_Alike):
    """Pairs marked one in `alike` should be close, and the others at least `margin` apart.

    The two halves of each step's batch make the pairs. Things are alike when
    they lead to the same consequences, not only when they look the same.
    """

    def __init__(self, weight: float = 1.0, *, margin: float = 1.0) -> None:
        super().__init__(weight, margin=margin)

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.distance_steps(block.rates, block.width, block.batch, block.input("alike"),
                                      self.margin, weight, signals)


class CosineContrast(_Alike):
    """Pairs marked one in `alike` should point the same way; the others' cosine should stay below `margin`."""

    def __init__(self, weight: float = 1.0, *, margin: float = 0.0) -> None:
        super().__init__(weight, margin=margin)

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.cosine_steps(block.rates, block.width, block.batch, block.input("alike"),
                                    self.margin, weight, signals)


class TripletContrast(PairedObjective):
    """Each row of the batch's first third should be nearer to its row of the second than of the third, by `margin`."""

    parts = 3

    def __init__(self, weight: float = 1.0, *, margin: float = 1.0) -> None:
        super().__init__(weight)
        self.margin: float = _finite_fp32(margin, "margin")

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.triplet_steps(block.rates, block.width, block.batch, self.margin, weight, signals)


class Recognition(PairedObjective):
    """Each row of the batch's first half should tell its partner in the second half from all the others.

    This is InfoNCE. A lower temperature cares more about the closest mistakes.
    """

    def __init__(self, weight: float = 1.0, *, temperature: float = 0.1) -> None:
        super().__init__(weight)
        self.temperature: float = _positive(temperature, "temperature")

    def _compare_block(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.recognition_steps(block.rates, block.width, block.batch, self.temperature, weight, signals)


class Consequences(Objective):
    """Two situations should look as different as their consequences are, and no more.

    Rows of `rates` should differ as much as their `rewards` do plus gamma
    times how much the rows `following` them differ, which a slow copy of the
    network supplies. This is a bisimulation objective: it lets a narrow layer
    drop what never matters.
    """

    def __init__(self, weight: float = 1.0, *, gamma: float = 0.9, seed: Seed = 0) -> None:
        super().__init__(weight)
        self.gamma: float = _finite_fp32(gamma, "gamma")
        if not 0.0 <= self.gamma < 1.0:
            raise ValueError("gamma must be in [0, 1)")
        self._random = Random(seed)

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        apart = self._random.randrange(1, block.rows) if block.rows > 1 else 1
        return backend.consequence_signals(block.rates, block.input("following"), block.input("rewards"), self.gamma,
                                           apart, weight, signals)
