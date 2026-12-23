"""Learners that Elisa Learn's library owns, by the numbers that stand for them."""

from __future__ import annotations

from array import array
from ctypes import c_char_p, c_uint64
from os import fsencode
from typing import TYPE_CHECKING, Any, NoReturn

from ._library_binding import explained
from ._library_calls import lend, quick, whole

if TYPE_CHECKING:
    from collections.abc import Callable

    from typing_extensions import Self

    from ._types import FilePath

_STORAGE, _NO_MEMORY = 6, 52


def done(status: int) -> None:
    """Raise what a status of the library says, if it is not success."""
    if status:
        kind = {_STORAGE: OSError, _NO_MEMORY: MemoryError}.get(status, ValueError)
        raise kind(explained(status))


class Handle:
    """One learner of the library, which goes when nothing refers to this any more.

    `kind` names the library's functions for it: `open`, or another that `how` names, takes `settings`, and `close` gives the learner back.
    """

    __slots__ = ("number", "_kind", "_close")

    def __init__(self, kind: str, *settings: Any, how: str = "open") -> None:  # noqa: ANN401 - what ctypes passes as it is
        self._hold(kind, how, *settings)

    @classmethod
    def load(cls, kind: str, path: FilePath) -> Self:
        """The learner of this kind that a file holds."""
        handle = cls.__new__(cls)
        handle._hold(kind, "load", c_char_p(fsencode(path)))
        return handle

    def _hold(self, kind: str, how: str, *settings: Any) -> None:  # noqa: ANN401 - what ctypes passes as it is
        number = array("Q", (0,))
        done(quick(f"{kind}_{how}")(*settings, *lend(number)))
        self.number: c_uint64 = whole(number[0])
        self._kind = kind
        self._close: Callable[..., int] = quick(f"{kind}_close")

    def save(self, path: FilePath) -> None:
        """Keep the learner in a file, which is replaced in one step."""
        done(quick(f"{self._kind}_save")(self.number, c_char_p(fsencode(path))))

    def __del__(self) -> None:
        # Without a number, `open` has refused.
        if hasattr(self, "_close"):
            self._close(self.number)

    def __reduce__(self) -> NoReturn:
        raise TypeError("a learner of the library can be neither copied nor pickled: save it and load it again")
