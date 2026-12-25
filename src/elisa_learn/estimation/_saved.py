"""Values that the library keeps as doubles, some settings and then cells, and their checkpoints."""

from __future__ import annotations

import os
from ctypes import c_char_p
from typing import TYPE_CHECKING, ClassVar

from .._callers import Closed, sharing
from .._handles import Handle
from .._library_binding import explained

if TYPE_CHECKING:
    from typing_extensions import Self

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


class Kept(Closed):
    """A value of the library's, whose functions `_KIND` names. A shallow copy is the same value, and a deep one goes its own way."""

    _KIND: ClassVar[str]
    _settings: memoryview[float]
    _cells: memoryview[float]

    def _hold(self, own: Handle) -> None:
        """Keep the library's value, and live views of its settings and its cells."""
        self._own, (self._settings, self._cells) = own, own.lent("dd")

    def __copy__(self) -> Self:
        return sharing(self)

    def save(self, path: FilePath) -> None:
        """Write a checkpoint to `path`, replacing the file only once it is complete."""
        self._own.save(path)

    @classmethod
    def load(cls, path: FilePath) -> Self:
        """The value that `save` wrote, or a program in Elisa or C."""
        kept = cls.__new__(cls)
        kept._hold(Handle.load(cls._KIND, path))
        return kept
