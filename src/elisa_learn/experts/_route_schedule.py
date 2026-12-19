"""Batch catalogues and compact schedules for native expert training."""

from __future__ import annotations

from array import array
from enum import IntFlag
from math import isfinite
from operator import index
from typing import NamedTuple

from .._credit._buffers import flat, zeros


class RouteFlags(IntFlag):
    """Operations requested after a route's inputs and signals are supplied."""

    UPDATE = 1
    EXPLORE = 2
    INPUT_SIGNALS = 4


_ALL_FLAGS = RouteFlags.UPDATE | RouteFlags.EXPLORE | RouteFlags.INPUT_SIGNALS
_UPDATE_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & RouteFlags.UPDATE)
_BACKWARD_FLAGS = tuple(value for value in range(_ALL_FLAGS + 1) if value & RouteFlags.INPUT_SIGNALS)


class PackedRouteResult(NamedTuple):
    """Flat answers in route order and input signals for requesting routes."""

    answers: array
    input_signals: array | None


class PackedTrainingRoutes:
    """A packed catalogue of input and signal batches and the order to train them.

    `batches` selects batch indices from the two flat FP32 catalogues.
    `flags` gives one combination of RouteFlags per route. It defaults to
    updating after every route. The final route must update. Optional
    `rates` supplies one FP32 learning rate per update, in update order.
    """

    __slots__ = ("_batch_size", "_batches", "_flags", "_inputs", "_largest",
                 "_requested_input_signals", "_signals", "_updates", "_rates")

    def __init__(self, inputs, signals, batches, *, batch_size, flags=None, rates=None):
        batch_size = index(batch_size)
        if batch_size <= 0:
            raise ValueError("batch_size must be positive")
        batch_ids = array("I", batches)
        encoded = bytes([RouteFlags.UPDATE]) * len(batch_ids) if flags is None else bytes(flags)
        if (not batch_ids or len(encoded) != len(batch_ids)
                or not encoded[-1] & RouteFlags.UPDATE):
            raise ValueError("supply one flag per route and end with an update")
        if max(encoded) > _ALL_FLAGS:
            raise ValueError("unknown packed route flags")
        self._inputs = flat(inputs, "inputs")
        self._signals = flat(signals, "signals")
        self._batches = memoryview(batch_ids.tobytes()).cast("I")
        self._flags = encoded
        self._batch_size = batch_size
        self._largest = max(batch_ids)
        self._updates = sum(map(encoded.count, _UPDATE_FLAGS))
        self._requested_input_signals = sum(map(encoded.count, _BACKWARD_FLAGS))
        self._rates = None
        if rates is not None:
            rates = array("f", rates)
            if len(rates) != self._updates or not all(map(isfinite, rates)):
                raise ValueError("supply one finite learning rate per packed route update")
            self._rates = memoryview(rates.tobytes()).cast("f")

    def __len__(self):
        return len(self._flags)

    def _bind(self, inputs, outputs):
        input_size = self._batch_size * inputs
        answer_size = self._batch_size * outputs
        catalog_size, tail = divmod(len(self._inputs), input_size)
        if tail or catalog_size <= self._largest:
            raise ValueError("packed routes select outside complete input batches")
        if len(self._signals) != catalog_size * answer_size:
            raise ValueError("packed inputs and signals must contain the same number of complete batches")
        answers = zeros(len(self) * answer_size)
        below = zeros(self._requested_input_signals * input_size)
        schedule = {"inputs": self._inputs, "signals": self._signals, "batches": self._batches,
                    "flags": self._flags, "answers": answers, "below": below, "input_size": input_size,
                    "answer_size": answer_size}
        result = PackedRouteResult(answers, below or None)
        return self._batch_size, schedule, input_size if below else 0, self._updates, result
