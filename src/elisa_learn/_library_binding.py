"""Loads Elisa Learn's C library, which `make library` builds, for the modules that call it."""

from __future__ import annotations

import ctypes
import sys
from array import array
from ctypes import POINTER, c_char_p, c_int32, c_uint32, c_uint64
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final
from ._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from ctypes import _CArgObject, _SimpleCData

    from typing_extensions import Buffer

    from ._types import Borrowed

ABI_VERSION: Final = 1


@lru_cache(maxsize=1)
def library() -> ctypes.CDLL:
    """The library, once it is known to have the interface these modules were written for."""
    suffix = {"darwin": ".dylib", "win32": ".dll"}.get(sys.platform, ".so")
    path = Path(__file__).with_name(f"_library{suffix}")
    if not path.is_file():
        raise ImportError("this needs Elisa Learn's library: build it with `make library`")
    loaded = ctypes.CDLL(str(path))
    loaded.elisa_learn_abi_version.restype = c_uint32
    if loaded.elisa_learn_abi_version() != ABI_VERSION:
        raise ImportError(f"{path} does not have version {ABI_VERSION} of the interface: rebuild it")
    loaded.elisa_learn_status_text.argtypes = [c_int32]
    loaded.elisa_learn_status_text.restype = c_char_p
    loaded.elisa_learn_running_call.argtypes = [c_uint64]
    loaded.elisa_learn_running_call.restype = c_char_p
    return loaded


def functions(prefix: str, signatures: Mapping[str, tuple[type, ...]], answer: type) -> dict[str, Callable[..., Any]]:
    """The library's functions named `elisa_learn_` and `prefix`, by the rest of their names.

    `signatures` gives each one's parameters, and all of them return `answer`.
    """
    found = {name: getattr(library(), f"elisa_learn_{prefix}{name}") for name in signatures}
    for name, function in found.items():
        function.argtypes = signatures[name]
        function.restype = answer
    return found


class Cancellation:
    """Set from any thread to make a long call that was given this give up."""

    def __init__(self) -> None:
        self._flag = c_uint32(0)

    def set(self) -> None:
        self._flag.value = 1


def flag(cancelled: Cancellation | None) -> _CArgObject | None:
    """What a cancellable function takes for `cancelled`."""
    return None if cancelled is None else ctypes.byref(cancelled._flag)


def lent(values: Buffer, kind: type[_SimpleCData[Any]], letter: str) -> tuple[Borrowed, int]:
    """Lend a contiguous buffer of numbers `letter` without copying it, and copy one that ctypes cannot lend."""
    view = as_view(values)
    if view.format != letter or not view.c_contiguous:
        raise TypeError(f"expected a contiguous float{8 * ctypes.sizeof(kind)} buffer")
    count = view.nbytes // ctypes.sizeof(kind)
    if not count:
        return None, 0
    array = kind * count
    borrowed = array.from_buffer_copy(view) if view.readonly else array.from_buffer(view)
    return ctypes.cast(borrowed, POINTER(kind)), count


def address(values: Buffer, held: list[object]) -> tuple[int, int]:
    """Where a flat, contiguous buffer of numbers is, for a struct that has a place for the address, and how many it has.

    `held` keeps the buffer where it is until the call is over. One that cannot be written to is copied, since the
    library only reads it.
    """
    view = as_view(values)
    held.append(view)
    if type(values) is array:
        return values.buffer_info()
    if not view.nbytes:
        return 0, 0
    first = ctypes.c_char.from_buffer(bytearray(view) if view.readonly else view)
    held.append(first)
    return ctypes.addressof(first), len(view)


def explained(status: int) -> str:
    """What a status other than zero means."""
    return library().elisa_learn_status_text(status).decode()
