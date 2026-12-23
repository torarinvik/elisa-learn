"""Checkpoints of values that the library keeps in one array of doubles."""

from __future__ import annotations

import os
from array import array
from ctypes import byref, c_char_p, c_uint64
from typing import TYPE_CHECKING

from .._library_binding import explained
from .._library_calls import count, quick

if TYPE_CHECKING:
    from .._types import FilePath

_STORAGE = 6


def settled(status: int, refusal: str | None = None) -> None:
    """Raise what a status other than zero means, in the words of `refusal` where there are any."""
    if status == _STORAGE:
        raise OSError(explained(status))
    if status:
        raise ValueError(refusal or explained(status))


def named(path: FilePath) -> c_char_p:
    """A path as functions that `quick` finds take it."""
    return c_char_p(os.fsencode(path))


def room_for(kind: str, path: FilePath) -> array[float]:
    """Zeroed cells for what `elisa_learn_{kind}_save` wrote to `path`."""
    cells = c_uint64()
    settled(quick(f"{kind}_saved")(named(path), byref(cells), count(1)))
    return array("d", bytes(8 * cells.value))
