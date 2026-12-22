"""A ridge learner kept, trained and saved by Elisa Learn's C library."""

from __future__ import annotations

import ctypes
import os
from array import array
from ctypes import POINTER, c_char_p, c_double, c_int32, c_size_t, c_uint32, c_uint64
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from .. import _library_binding

if TYPE_CHECKING:
    from collections.abc import Buffer

_COUNTS: Final = 5
_CANCELLED: Final = 5
_COUNT = (POINTER(c_uint64), c_size_t)
_REAL = (POINTER(c_double), c_size_t)
_LEARNER = (*_COUNT, *_REAL)
# The parameters of each function that answers a status, as elisa_learn.h declares them.
SIGNATURES: Final = {
    "begin": (*_LEARNER, c_uint64, c_uint64, c_double),
    "share": (*_LEARNER, c_uint64),
    "observe": (*_LEARNER, *_REAL, *_REAL, POINTER(c_uint32)),
    "merge": (*_LEARNER, *_LEARNER),
    "solve": _LEARNER,
    "coefficients": (*_LEARNER, *_REAL),
    "predict": (*_LEARNER, *_REAL, *_REAL),
    "evaluate": (*_LEARNER, *_REAL, *_REAL, *_REAL),
    "save": (*_LEARNER, c_char_p),
    "saved_cells": (c_char_p, *_COUNT),
    "load": (*_LEARNER, c_char_p),
}


class RidgeError(ValueError):
    """The learner refused a call and is as it was before. `status` is the C interface's number for the reason."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class RidgeCancelled(RidgeError):
    """The update was given up and nothing of it was kept."""


class Cancellation:
    """Set from any thread to make an update that was given this give up."""

    def __init__(self) -> None:
        self._flag = c_uint32(0)

    def set(self) -> None:
        self._flag.value = 1


@lru_cache(maxsize=1)
def _functions() -> dict[str, Any]:
    return _library_binding.functions("ridge_", SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _cells() -> Any:
    return _library_binding.functions("ridge_", {"cells": (c_uint64, c_uint64)}, c_uint64)["cells"]


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise (RidgeCancelled if status == _CANCELLED else RidgeError)(status, _library_binding.explained(status))


def _reals(values: Buffer) -> tuple[object, int]:
    """Lend a contiguous float64 buffer without copying it, and copy one that ctypes cannot lend."""
    view = memoryview(values)
    if view.format != "d" or not view.c_contiguous:
        raise TypeError("expected a contiguous float64 buffer")
    count = view.nbytes // 8
    if not count:
        return None, 0
    kind = c_double * count
    lent = kind.from_buffer_copy(view) if view.readonly else kind.from_buffer(view)
    return ctypes.cast(lent, POINTER(c_double)), count


class RidgeLearner:
    """Fit a linear map to rows of features and responses, a few rows at a time.

    The state is two arrays this object owns. Everything else happens in the library, which releases the
    interpreter while it works. Use one learner from one thread at a time.
    """

    def __init__(self, width: int, outputs: int, penalty: float) -> None:
        if width < 0 or outputs < 0:
            raise ValueError("a learner's dimensions are positive")
        self._lend(_cells()(width, outputs))
        _call("begin", *self._learner, width, outputs, penalty)

    def _lend(self, cells: int) -> None:
        self._counts = array("Q", bytes(8 * _COUNTS))
        self._cells = array("d", bytes(8 * cells))
        counts, _ = self._counts.buffer_info()
        address, _ = self._cells.buffer_info()
        self._learner = (ctypes.cast(counts, POINTER(c_uint64)), _COUNTS, ctypes.cast(address, POINTER(c_double)), cells)

    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> RidgeLearner:
        """The learner a checkpoint holds, whichever language saved it."""
        name = os.fsencode(path)
        needed = c_uint64()
        _call("saved_cells", name, ctypes.byref(needed), 1)
        learner = cls.__new__(cls)
        learner._lend(needed.value)
        _call("load", *learner._learner, name)
        return learner

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with this learner's checkpoint."""
        _call("save", *self._learner, os.fsencode(path))

    @property
    def width(self) -> int:
        return self._counts[0]

    @property
    def outputs(self) -> int:
        return self._counts[1]

    @property
    def observations(self) -> int:
        return self._counts[2]

    @property
    def revision(self) -> int:
        """How many times what the learner knows has changed."""
        return self._counts[3]

    def share(self, shares: int) -> None:
        """Take one of `shares` equal parts of the prior, before any observation, for a learner to be merged."""
        _call("share", *self._learner, shares)

    def observe(self, features: Buffer, responses: Buffer, *, cancelled: Cancellation | None = None) -> None:
        """Add rows. A refused or cancelled call adds none of them."""
        flag = None if cancelled is None else ctypes.byref(cancelled._flag)
        _call("observe", *self._learner, *_reals(features), *_reals(responses), flag)

    def merge(self, other: RidgeLearner) -> None:
        """Add everything `other` has seen."""
        _call("merge", *self._learner, *other._learner)

    def solve(self) -> None:
        """Bring the coefficients up to date with every observation."""
        _call("solve", *self._learner)

    def coefficients(self) -> array[float]:
        """One row per feature, one column per output."""
        weights = array("d", bytes(8 * self.width * self.outputs))
        _call("coefficients", *self._learner, *_reals(weights))
        return weights

    def predict(self, features: Buffer) -> array[float]:
        lent, count = _reals(features)
        means = array("d", bytes(8 * (count // self.width) * self.outputs))
        _call("predict", *self._learner, lent, count, *_reals(means))
        return means

    def evaluate(self, features: Buffer, responses: Buffer) -> float:
        """The mean squared error over every output of every row."""
        error = c_double()
        _call("evaluate", *self._learner, *_reals(features), *_reals(responses), ctypes.byref(error), 1)
        return error.value
