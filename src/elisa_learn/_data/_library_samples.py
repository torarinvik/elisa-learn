"""Calls into Elisa Learn's library that prepare samples and draw from Python's random generator."""

from __future__ import annotations

from array import array
from ctypes import (
    POINTER,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
)
from functools import lru_cache
from random import Random
from typing import TYPE_CHECKING, Any, Final

from .. import _library_binding

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Sequence

    from .._types import Seed

_REALS: Final = (POINTER(c_double), c_size_t)
_FRAMES: Final = (POINTER(c_float), c_size_t)
_WORDS: Final = (POINTER(c_uint32), c_size_t)
_PLACES: Final = (POINTER(c_uint64), c_size_t)
# The parameters of each function, as elisa_learn.h declares them.
SIGNATURES: Final = {
    "samples_moments": (*_REALS, c_double, *_REALS, *_REALS),
    "samples_ranges": (*_REALS, *_REALS, *_REALS),
    "samples_between": (*_REALS, c_double, c_double, *_REALS, *_REALS),
    "samples_scale": (*_REALS, *_REALS, *_REALS),
    "samples_unscale": (*_REALS, *_REALS, *_REALS),
    "samples_present": (*_FRAMES, c_uint64, c_uint64, c_uint64, *_FRAMES),
    "samples_side_by_side": (*_FRAMES, c_uint64, c_uint64, c_uint64, *_FRAMES),
    "samples_averages": (*_REALS, *_REALS),
    "samples_part_starts": (c_uint64, *_PLACES),
    "draw_uniforms": (*_WORDS, c_double, *_FRAMES),
    "draw_normals": (*_WORDS, c_double, *_FRAMES),
    "draw_order": (*_WORDS, *_PLACES),
    "stratify": (*_PLACES, *_PLACES, c_uint64),
    "draw_moons": (*_WORDS, c_double, *_REALS),
    "draw_spirals": (*_WORDS, c_uint64, c_double, c_double, *_REALS),
}
_KINDS: Final = {"d": c_double, "f": c_float, "I": c_uint32, "Q": c_uint64}


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("", SIGNATURES, c_int32)


def call(name: str, *arguments: array[Any] | float) -> None:
    """Call a function, whose arrays are lent to it."""
    lent: list[Any] = []
    for given in arguments:
        if isinstance(given, array):
            lent += _library_binding.lent(given, _KINDS[given.typecode], given.typecode)
        else:
            lent.append(given)
    status = _functions()[name](*lent)
    if status:
        raise ValueError(_library_binding.explained(status))


def zeros(kind: str, count: int) -> array[Any]:
    """An array of zeros."""
    return array(kind, [0]) * count


def generator_state(seed: Seed) -> array[int]:
    """Where `random.Random(seed)` starts, for any seed it takes."""
    return array("I", Random(seed).getstate()[1])


def rows_of(flat: array[float], width: int) -> list[list[float]]:
    """A flat array as a list of rows."""
    values = flat.tolist()
    return [values[first:first + width] for first in range(0, len(values), width)]


def flattened(kind: str, rows: Iterable[Sequence[float]]) -> array[Any]:
    """Rows as one flat array."""
    flat = array(kind)
    for row in rows:
        flat.extend(row)
    return flat
