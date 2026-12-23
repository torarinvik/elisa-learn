"""Batch catalogues and compact schedules for native expert training."""

from __future__ import annotations

from array import array
from enum import IntFlag
from operator import index
from typing import TYPE_CHECKING, NamedTuple, SupportsIndex

from .._credit._buffers import flat, zeros
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._types import LayerRecord, LentRecord, Numbers
    from ._bindings import TeamLayout
    from ._network import ExpertNetwork


class RouteFlags(IntFlag):
    """Operations requested after a route's inputs and signals are supplied."""

    UPDATE = 1
    EXPLORE = 2
    INPUT_SIGNALS = 4


_UPDATE = RouteFlags.UPDATE.value
_INPUT_SIGNALS = RouteFlags.INPUT_SIGNALS.value
_ALL_FLAGS = _UPDATE | RouteFlags.EXPLORE.value | _INPUT_SIGNALS
_UPDATE_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & _UPDATE)
_BACKWARD_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & _INPUT_SIGNALS)
_DEFAULT_FLAG = bytes([_UPDATE])


class PackedRouteResult(NamedTuple):
    """Flat answers in route order and input signals for requesting routes."""

    answers: array[float]
    input_signals: array[float] | None


class PackedTrainingRoutes:
    """A packed catalogue of input and signal batches and the order to train them.

    `batches` selects batch indices from the two flat FP32 catalogues.
    `flags` gives one combination of RouteFlags per route. It defaults to
    updating after every route. The final route must update. Optional
    `rates` supplies one FP32 learning rate per update, in update order.
    """

    __slots__ = ("_batch_size", "_batches", "_flags", "_inputs", "_largest",
                 "_requested_input_signals", "_signals", "_updates", "_rates")

    def __init__(self, inputs: Numbers, signals: Numbers, batches: Iterable[int], *, batch_size: SupportsIndex,
                 flags: Iterable[SupportsIndex] | None = None, rates: Iterable[float] | None = None) -> None:
        batch_size = index(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        batch_ids = array("I", batches)
        count = len(batch_ids)
        encoded = _DEFAULT_FLAG * count if flags is None else bytes(flags)
        if not count or len(encoded) != count or not encoded[-1] & _UPDATE:
            raise ValueError("supply one flag per route and end with an update")
        last = encoded[-1]
        uniform = flags is None or encoded.count(last) == count
        if (last if uniform else max(encoded)) > _ALL_FLAGS:
            raise ValueError("unknown packed route flags")
        self._inputs = flat(inputs, "inputs")
        self._signals = flat(signals, "signals")
        # The column is private to the schedule; lend it read-only.
        self._batches = memoryview(batch_ids).toreadonly()
        self._flags = encoded
        self._batch_size = batch_size
        self._largest = max(batch_ids)
        if uniform:
            self._updates = count
            self._requested_input_signals = count if last & _INPUT_SIGNALS else 0
        else:
            self._updates = sum(map(encoded.count, _UPDATE_FLAGS))
            self._requested_input_signals = sum(map(encoded.count, _BACKWARD_FLAGS))
        self._rates: memoryview[float] | None = None
        if rates is not None:
            # Validate the immutable snapshot that the native call will read.
            if type(rates) is not array or rates.typecode != "f":
                rates = array("f", rates)
            snapshot = memoryview(rates.tobytes())
            words = snapshot.cast("I")
            if len(words) != self._updates or not _cpu_backend().finite_fp32_bits(words):
                raise ValueError("supply one finite learning rate per packed route update")
            self._rates = snapshot.cast("f")

    def __len__(self) -> int:
        return len(self._flags)

    def _bind(self, inputs: int, outputs: int) -> tuple[int, LentRecord, int, int, PackedRouteResult]:
        input_size = self._batch_size * inputs
        answer_size = self._batch_size * outputs
        catalog_size, tail = divmod(len(self._inputs), input_size)
        if tail or catalog_size <= self._largest:
            raise ValueError("packed routes select outside complete input batches")
        if len(self._signals) != catalog_size * answer_size:
            raise ValueError("packed inputs and signals must contain the same number of complete batches")
        answers = zeros(len(self._flags) * answer_size)
        below = zeros(self._requested_input_signals * input_size)
        schedule = {"inputs": self._inputs, "signals": self._signals, "batches": self._batches,
                    "flags": self._flags, "answers": answers, "below": below, "input_size": input_size,
                    "answer_size": answer_size}
        result = PackedRouteResult(answers, below or None)
        return self._batch_size, schedule, input_size if below else 0, self._updates, result


class _ExpertBindingRevision:
    __slots__ = ("mark", "__weakref__")

    def __init__(self) -> None:
        self.mark = 0


class _NestedRoute:
    """One child owns both the latest forward pass and any pending update at its slot."""

    __slots__ = ("owner", "generation")

    def __init__(self, owner: ExpertNetwork) -> None:
        self.owner = owner
        # The owner's step count after that pass.
        self.generation: int | None = None


class _PendingUpdates:
    """Reusable native schedule for credit spanning several forward passes."""

    def __init__(self, count: int) -> None:
        self.starts = array("I", [0]) * (count + 1)
        self.records: list[LayerRecord] = []
        self.depths = array("I", [0]) * count
        self.layout: TeamLayout = {"starts": self.starts, "depths": self.depths, "threads": 1}
        self.active = memoryview(array("I", [0]) * count)
        self.nested = memoryview(array("I", [0]) * count)
        self.counts: LentRecord = None

    def remember(self, team: TeamLayout, gradients: bool) -> None:
        backend = _cpu_backend()
        schedule = backend.schedule_team if gradients else backend.schedule_routers
        counts = schedule(team["depths"], team["starts"], self.counts is None,
                          self.starts, self.active, self.nested)
        if not counts["active"]:
            raise ValueError("the expert schedule must match the network layout")
        self.counts = counts
