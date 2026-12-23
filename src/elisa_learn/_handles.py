"""Learners that Elisa Learn's library owns, by the numbers that stand for them."""

from __future__ import annotations

from array import array
from ctypes import c_uint64
from typing import TYPE_CHECKING, Any, NoReturn

from ._library_binding import explained
from ._library_calls import lend, quick, whole

if TYPE_CHECKING:
    from collections.abc import Callable

_NO_MEMORY = 52


def done(status: int) -> None:
    """Raise what a status of the library says, if it is not success."""
    if status:
        raise MemoryError(explained(status)) if status == _NO_MEMORY else ValueError(explained(status))


class Handle:
    """One learner of the library, which goes when nothing refers to this any more.

    `kind` names the library's functions for it: `open` takes `settings`, and `close` gives the learner back.
    """

    __slots__ = ("number", "_close")

    def __init__(self, kind: str, *settings: Any) -> None:  # noqa: ANN401 - what ctypes passes as it is
        number = array("Q", (0,))
        done(quick(f"{kind}_open")(*settings, *lend(number)))
        self.number: c_uint64 = whole(number[0])
        self._close: Callable[..., int] = quick(f"{kind}_close")

    def __del__(self) -> None:
        # Without a number, `open` has refused.
        if hasattr(self, "_close"):
            self._close(self.number)

    def __reduce__(self) -> NoReturn:
        raise TypeError("a learner of the library can be neither copied nor pickled")
