"""Calls into Elisa Learn's C library that small steps repeat, where converting the arguments would cost more than the work.

ctypes converts every argument of a function that declares its parameters. The functions here declare none, so they
take only what `lend`, `count`, `whole` and `choice` made, which ctypes passes as it is.
"""

from __future__ import annotations

from ctypes import byref, c_char, c_char_p, c_size_t, c_uint32, c_uint64
from typing import TYPE_CHECKING, Any, Final

from ._library_binding import library

if TYPE_CHECKING:
    from array import array

count: Final[Any] = c_size_t.from_param
whole: Final[Any] = c_uint64.from_param
choice: Final[Any] = c_uint32.from_param
_NOTHING: Final[tuple[Any, Any]] = None, count(0)
_first: Final[Any] = c_char.from_buffer


def quick(name: str) -> Any:
    """The library's function `elisa_learn_{name}`, which answers a status, for arguments made here."""
    return library()[f"elisa_learn_{name}"]


def lend(values: array[Any] | memoryview) -> tuple[Any, Any]:
    """The address of a flat, contiguous buffer and its length, for as long as the result is kept.

    The caller has checked the type of its values. A read-only buffer is lent too, for functions that only read it.
    """
    length = len(values)
    if not length:
        return _NOTHING
    if type(values) is memoryview and values.readonly:
        owner = values.obj
        # The address of bytes is had without a copy. Other read-only memory, or a part of some bytes, is copied.
        return c_char_p.from_param(owner if type(owner) is bytes and values.nbytes == len(owner) else bytes(values)), count(length)
    return byref(_first(values)), count(length)
