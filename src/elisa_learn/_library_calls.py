"""Calls into Elisa Learn's C library that small steps repeat, where converting the arguments would cost more than the work.

ctypes converts every argument of a function that declares its parameters. The functions here declare none, so they
take only what `lend`, `count`, `whole` and `choice` made, which ctypes passes as it is.
"""

from __future__ import annotations

from ctypes import byref, c_char, c_char_p, c_size_t, c_uint32, c_uint64
from functools import lru_cache
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final

from ._library_binding import library

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable

count: Final[Any] = c_size_t.from_param
whole: Final[Any] = c_uint64.from_param
choice: Final[Any] = c_uint32.from_param
_NOTHING: Final[tuple[Any, Any]] = None, count(0)
_first: Final[Any] = c_char.from_buffer
# How long a native call may keep Ctrl-C waiting, in seconds, and how many turns the first one takes.
_BRIEF: Final = 0.1
_FIRST_PIECE: Final = 16


@lru_cache(maxsize=None)
def quick(name: str) -> Callable[..., int]:
    """The library's function `elisa_learn_{name}`, which answers a status, for arguments made here."""
    return library()[f"elisa_learn_{name}"]


@lru_cache(maxsize=None)
def sizing(name: str) -> Callable[..., int]:
    """The same for a function that answers how much room something takes."""
    function = library()[f"elisa_learn_{name}"]
    function.restype = c_uint64
    return function


def fields(kind: type, *names: str) -> list[tuple[str, type]]:
    """The fields of a structure that all have one kind."""
    return [(name, kind) for name in names]


def lend(values: array[Any] | memoryview[Any]) -> tuple[Any, Any]:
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


def in_pieces(turns: int, taken: Callable[[int, int], int], first: int = _FIRST_PIECE) -> int:
    """Take many turns in native calls so brief that Python can act on Ctrl-C between them, and return how many it took.

    `taken` gets how many turns there were before and how many to take, and answers how many it did take: fewer where
    the environment ended the call. The first call takes `first`, few where one turn may be long.
    """
    done, piece = 0, first
    while done < turns:
        started, asked = perf_counter(), min(piece, turns - done)
        made = taken(done, asked)
        done += made
        if made < asked:
            break
        piece = max(1, int(asked * min(_BRIEF / max(perf_counter() - started, 1e-9), 64.0)))
    return done
