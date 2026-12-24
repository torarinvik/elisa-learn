"""A ridge learner kept, trained and saved by Elisa Learn's C library."""

from __future__ import annotations

import ctypes
import os
from array import array
from ctypes import POINTER, c_char_p, c_double, c_int32, c_size_t, c_uint32, c_uint64
from enum import Enum
from functools import lru_cache
from typing import TYPE_CHECKING, Final

from .. import _library_binding
from .._callers import Closed
from .._library_binding import Cancellation

if TYPE_CHECKING:
    from collections.abc import Callable

    from typing_extensions import Buffer

    from .._types import Borrowed

_COUNTS: Final = 5
_CANCELLED: Final = 5
_COUNT = (POINTER(c_uint64), c_size_t)
_REAL = (POINTER(c_double), c_size_t)
_LEARNER = (*_COUNT, *_REAL)
# The parameters of each function that answers a status, as elisa_learn.h declares them.
SIGNATURES: Final = {
    "begin": (*_LEARNER, c_uint64, c_uint64, c_double),
    "begin_rounded": (*_LEARNER, c_uint64, c_uint64, c_double, c_uint32),
    "rounding": (*_LEARNER, POINTER(c_uint32), c_size_t),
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


class Rounding(Enum):
    """What a learner does with what rounding takes from its numbers at every row."""

    DROPPED = 0
    """It is lost. This is the fastest, and exact enough for ordinary data."""
    KEPT = 1
    """It is kept and added again, for up to 1.7 times the time and twice the memory. Choose it where features nearly
    repeat each other or the penalty is very small. With features alike to one part in a million the largest error of a
    weight was 3e-8, and 5e-7 without it."""


class RidgeError(ValueError):
    """The learner refused a call and is as it was before. `status` is the C interface's number for the reason."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class RidgeCancelled(RidgeError):
    """The update was given up and nothing of it was kept."""


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("ridge_", SIGNATURES, c_int32)


@lru_cache(maxsize=1)
def _cells() -> Callable[..., int]:
    return _library_binding.functions("ridge_", {"rounded_cells": (c_uint64, c_uint64, c_uint32)}, c_uint64)["rounded_cells"]


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise (RidgeCancelled if status == _CANCELLED else RidgeError)(status, _library_binding.explained(status))


def _reals(values: Buffer) -> tuple[Borrowed, int]:
    return _library_binding.lent(values, c_double, "d")


class RidgeLearner(Closed):
    """Fit a linear map to rows of features and responses, a few rows at a time.

    The state is two arrays this object owns. Everything else happens in the library, which releases the
    interpreter while it works. Use one learner from one thread at a time. How rows are divided into calls
    does not change a bit of what it learns.
    """

    def __init__(self, width: int, outputs: int, penalty: float, rounding: Rounding = Rounding.DROPPED) -> None:
        if width < 0 or outputs < 0:
            raise ValueError("a learner's dimensions are positive")
        self._lend(_cells()(width, outputs, rounding.value))
        _call("begin_rounded", *self._learner, width, outputs, penalty, rounding.value)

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
    def rounding(self) -> Rounding:
        """What the learner does with rounding, as chosen when it was made."""
        kind = c_uint32()
        _call("rounding", *self._learner, ctypes.byref(kind), 1)
        return Rounding(kind.value)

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
        _call("observe", *self._learner, *_reals(features), *_reals(responses), _library_binding.flag(cancelled))

    def merge(self, other: RidgeLearner) -> None:
        """Add everything `other` has seen, which treats rounding as this one does."""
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
