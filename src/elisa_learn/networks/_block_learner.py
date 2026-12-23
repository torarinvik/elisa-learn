"""Block learning, with and without a curvature, by Elisa Learn's C library."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    create_string_buffer,
)
from dataclasses import dataclass
from functools import cache, lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Final, Generic

from .. import _library_binding
from ._dense_network import (
    _CANCELLED,
    _CELLS,
    _COUNTS,
    _DIVERGED,
    _NETWORK,
    _REALS,
    FitStopped,
    Fitted,
    Loss,
    NetworkArrays,
    NetworkError,
    Rule,
    _frames,
    _reals,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from typing_extensions import Buffer, Unpack

    from .._library_binding import Cancellation
    from .._types import Borrowed, LibraryRule

_PROGRESS: Final = 8
# How long a device's words for a refusal may be.
_MESSAGE: Final = 512
_CURVATURES: Final = {None: 0, "gauss_newton": 1, "empirical_fisher": 2}
# What the wide matrix products of a GPU read.
_PRODUCTS: Final = {"single": 0, "half": 1, "plain_half": 2}


class SampleRange(Structure):
    """`ElisaLearnSampleRange`."""

    _fields_ = [(name, c_uint32) for name in ("first", "whole")]


class PassPlan(Structure):
    """`ElisaLearnPassPlan`."""

    _fields_ = [(name, c_uint32) for name in ("passes", "products", "input_halves", "half_rates")]


class BlockPlan(Structure):
    """`ElisaLearnBlockPlan`."""

    _fields_ = [*((name, c_uint64) for name in ("length", "sequence")),
                *((name, c_double) for name in ("forgetting", "whiten", "whiten_cut", "whiten_band", "damping",
                                                "damping_floor", "curvature_decay", "step_bound")),
                *((name, c_uint32) for name in ("calibrated", "curvature", "probe_every", "invert_every",
                                                "curvature_block", "probe_seed", "trust", "halves"))]


class BlockDetails(Structure):
    """`ElisaLearnBlockDetails`."""

    _fields_ = [("samples", SampleRange), ("device", PassPlan)]


_LEARNER: Final = (*_NETWORK, *_COUNTS, *_REALS)
SIGNATURES: Final = {
    "begin": (*_LEARNER, POINTER(BlockPlan)),
    "train_detailed": (*_LEARNER, POINTER(Rule), POINTER(BlockPlan), POINTER(BlockDetails), *_REALS, *_CELLS, *_CELLS, *_REALS, *_REALS, c_uint64,
              c_char_p, c_size_t, POINTER(c_uint32)),
    "save": (*_LEARNER, c_char_p),
    "saved": (c_char_p, *_COUNTS),
    "load": (*_LEARNER, c_char_p),
}


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("blocks_", SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _values() -> Callable[..., int]:
    return _library_binding.functions("blocks_", {"values": (*_COUNTS, c_uint64, POINTER(BlockPlan))}, c_uint64)["values"]


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise NetworkError(status, _library_binding.explained(status))


@lru_cache(maxsize=1)
def _open() -> Callable[..., int]:
    return _library_binding.functions("device_", {"open": (c_char_p, c_char_p, *_COUNTS, c_char_p, c_size_t)}, c_int32)["open"]


@cache
def _device(kind: str) -> int:
    """The library's handle of a backend built beside this package, which stays open for the process, or 0 for the CPU."""
    if kind == "cpu":
        return 0
    handle, message = (c_uint64 * 1)(), create_string_buffer(_MESSAGE)
    status = _open()(kind.encode(), os.fsencode(Path(__file__).parents[1]), handle, 1, message, _MESSAGE)
    if status:
        raise NetworkError(status, message.value.decode() or _library_binding.explained(status))
    return handle[0]


@dataclass(frozen=True)
class BlockTimes:
    """The seconds of one `train`: in all, in calls to the device, the device's own, and this process's processor time."""

    elapsed: float
    calls: float
    device: float
    processor: float


class BlockLearner(Generic[Loss]):
    """Trains a `DenseNetwork` or `DensePopulation` in blocks of `block` steps.

    The weights stay still while a block is taken. Its exact reverse gives
    every neuron its credit at every step, and the weights move once. The
    settings mean what they do in `MultilayerGLE.train_blocks`: `curvature` is
    None, "gauss_newton" or "empirical_fisher", and without one the network's
    own optimizer moves the weights. With `sequence`, the lessons are
    independent sequences of that many steps, each from rest.

    The learner trains the network in place and holds what blocks need besides:
    the gains of the calibrated boundary, the curvature's factors and the
    damping. `save` keeps both, and `load` gives them back.

    `device` is "cpu", or "metal", "cuda" or "rocm" for a GPU whose backend is
    built. A call to `train` hands everything to the GPU and brings it back,
    so let one call take many passes. The ROCm path is untested.
    """

    def __init__(self, network: NetworkArrays[Loss], *, block: int, sequence: int = 0, boundary: str = "calibrated",
                 forgetting: float = 0.99, whiten: float = 0.0, whiten_cut: float | None = None,
                 whiten_band: float = 0.0, curvature: str | None = None, damping: float = 0.1,
                 curvature_decay: float = 0.95, trust: bool = False, probe_seed: int = 0, probe_every: int = 4,
                 damping_floor: float = 0.01, step_bound: float | None = 0.005, curvature_block: int = 0,
                 invert_every: int = 1, matrix_precision: str = "single", device: str = "cpu") -> None:
        if boundary not in ("zero", "calibrated"):
            raise ValueError(f"unknown boundary {boundary!r}; choose zero or calibrated")
        if curvature not in _CURVATURES:
            raise ValueError(f"unknown curvature {curvature!r}; choose gauss_newton or empirical_fisher")
        if matrix_precision not in _PRODUCTS:
            raise ValueError(f"unknown matrix_precision {matrix_precision!r}; choose single, half or plain_half")
        if min(block, sequence, probe_every, invert_every, curvature_block) < 0:
            raise ValueError("a learner's intervals and sizes are not negative")
        self.network = network
        self._device = _device(device)
        self._plan = BlockPlan(block, sequence, forgetting, whiten, whiten_cut or 0.0, whiten_band, damping,
                               damping_floor, curvature_decay, step_bound or 0.0, boundary == "calibrated",
                               _CURVATURES[curvature], probe_every, invert_every, curvature_block,
                               probe_seed % 2**32, trust)
        self._details = BlockDetails(device=PassPlan(products=_PRODUCTS[matrix_precision]))
        self.times = BlockTimes(0.0, 0.0, 0.0, 0.0)
        count = _values()(*network._lent_counts(), network._networks, byref(self._plan))
        self._progress, self._kept = array("Q", bytes(8 * _PROGRESS)), array("d", bytes(8 * count))
        _call("begin", *self._lent(), byref(self._plan))

    def _lent(self) -> tuple[Borrowed | int, ...]:
        address, length = self._progress.buffer_info()
        return (*self.network._network, (c_uint64 * length).from_address(address), length, *_reals(self._kept))

    @property
    def dampings(self) -> tuple[float, ...]:
        """Each network's damping, which the trust region moves."""
        return tuple(self._kept[::len(self._kept) // self.network._networks])

    @property
    def folds(self) -> int:
        """How many times the curvature has taken in a gradient."""
        return self._progress[1]

    @property
    def judged(self) -> tuple[int, int]:
        """How many steps the trust region kept, and how many it took back."""
        return self._progress[2], self._progress[3]

    def train(self, inputs: Buffer, targets: Buffer, *, rates: Sequence[float], cancelled: Cancellation | None = None,
              **rule: Unpack[LibraryRule]) -> Fitted[Loss]:
        """Take one pass over the lessons for each of `rates`, the passes' learning rates, in one call.

        The rule's settings are those of `DenseNetwork.train`, without its `eta`. A pass's loss is the mean over its
        blocks, each before its step. `times` then says where the time went. A training that is cancelled or diverges
        raises FitStopped.
        """
        networks = self.network._networks
        losses, seconds = array("d", bytes(8 * networks * len(rates))), array("d", bytes(8 * 4))
        message = create_string_buffer(_MESSAGE)
        status = _functions()["train_detailed"](*self._lent(), self.network._rule(**rule), byref(self._plan), byref(self._details),
                                       *_reals(array("d", rates)), *_frames(inputs), *_frames(targets),
                                       *_reals(losses), *_reals(seconds), self._device, message, _MESSAGE,
                                       _library_binding.flag(cancelled))
        self.times: BlockTimes = BlockTimes(*seconds)
        fitted = Fitted(self.network._entries(losses, networks), self.network._entries(array("d"), networks),
                        seconds[:1], None)
        if status in (_CANCELLED, _DIVERGED):
            raise FitStopped(status, _library_binding.explained(status), fitted)
        if status:
            raise NetworkError(status, message.value.decode() or _library_binding.explained(status))
        return fitted

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint of the learner and its network."""
        _call("save", *self._lent(), os.fsencode(path))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from a checkpoint of a learner with the same networks and the same kind of curvature."""
        name, sizes = os.fsencode(path), (c_uint64 * 3)()
        _call("saved", name, sizes, 3)
        if tuple(sizes) != (len(self.network.activations), len(self.network._cells), len(self._kept)):
            raise ValueError("the checkpoint holds another kind of learner")
        _call("load", *self._lent(), name)
