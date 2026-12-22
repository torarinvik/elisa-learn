"""Loads Elisa Learn's C library, which `make library` builds, for the modules that call it."""

from __future__ import annotations

import ctypes
import sys
from ctypes import c_char_p, c_int32, c_uint32
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Mapping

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
    return loaded


def functions(prefix: str, signatures: Mapping[str, tuple[type, ...]], answer: type) -> dict[str, Any]:
    """The library's functions named `elisa_learn_` and `prefix`, by the rest of their names.

    `signatures` gives each one's parameters, and all of them return `answer`.
    """
    found = {name: getattr(library(), f"elisa_learn_{prefix}{name}") for name in signatures}
    for name, function in found.items():
        function.argtypes = signatures[name]
        function.restype = answer
    return found


def explained(status: int) -> str:
    """What a status other than zero means."""
    return library().elisa_learn_status_text(status).decode()
