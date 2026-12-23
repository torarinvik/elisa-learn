"""The state of Python's random numbers, as the native library keeps it."""

from __future__ import annotations

from array import array
from random import Random
from typing import TYPE_CHECKING

from ._layers import _cpu_backend

if TYPE_CHECKING:
    from ._types import Seed


def random_state(seed: Seed) -> array[float]:
    """What `random.Random(seed)` starts from: its words, which of them comes next, and room for a number left over."""
    state = array("d", bytes(8 * 627))
    if type(seed) is int and 0 <= seed < 2**64:
        _cpu_backend().seed_random(state, seed)
    else:
        state[:625] = array("d", Random(seed).getstate()[1])
    return state
