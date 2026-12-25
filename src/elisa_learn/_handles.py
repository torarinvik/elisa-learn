"""Learners that Elisa Learn's library owns, by the numbers that stand for them."""

from __future__ import annotations

from array import array
from ctypes import c_char_p, c_double, c_float, c_ubyte, c_uint32, c_uint64
from os import fsencode
from typing import TYPE_CHECKING, Any, Final, NoReturn

from ._library_binding import explained, library
from ._library_calls import lend, quick, whole

if TYPE_CHECKING:
    from collections.abc import Callable

    from typing_extensions import Self

    from ._types import FilePath

_STORAGE, _NO_MEMORY = 6, 52
# A function of the caller's asks for a change to the learner that the call around it works with.
RUNNING: Final = 56
# The kinds whose `copy` opens another learner that goes its own way.
_COPIED: Final = frozenset(("followed_state", "followed_situation", "guess_cloud", "estimator_trust", "owned_hierarchy",
                                     "owned_correction"))
_KINDS: Final = {"Q": c_uint64, "I": c_uint32, "B": c_ubyte, "f": c_float, "d": c_double}


def done(status: int, learner: int = 0, refusal: str | None = None) -> None:
    """Raise what a status of the library says, if it is not success. A `learner` that is busy also says with what.

    `refusal` says in the caller's words why values were refused.
    """
    if status == RUNNING and learner:
        raise still_running(learner) or RuntimeError("a call is still running on this learner")
    if status:
        kind = {_STORAGE: OSError, _NO_MEMORY: MemoryError}.get(status, ValueError)
        raise kind(refusal if refusal and kind is ValueError else explained(status))


def still_running(learner: int) -> RuntimeError | None:
    """What to raise while a call on the learner has not come back, or None where there is none."""
    name = library().elisa_learn_running_call(learner).decode()
    return RuntimeError(f"{name} is still running on this learner") if name else None


class Handle:
    """One learner of the library, which goes when nothing refers to this any more.

    `kind` names the library's functions for it: `open`, or another that `how` names, takes `settings`, and `close` gives the learner back.
    """

    __slots__ = ("key", "number", "_kind", "_close")

    def __init__(self, kind: str, *settings: Any, how: str = "open") -> None:  # noqa: ANN401 - what ctypes passes as it is
        self._hold(kind, how, *settings)

    @classmethod
    def load(cls, kind: str, path: FilePath) -> Self:
        """The learner of this kind that a file holds."""
        handle = cls.__new__(cls)
        handle._hold(kind, "load", c_char_p(fsencode(path)))
        return handle

    @classmethod
    def adopted(cls, kind: str, key: int) -> Self:
        """The learner that a function of the library has just made, whose own refusals the caller has read."""
        handle = cls.__new__(cls)
        handle._keep(kind, key)
        return handle

    def _hold(self, kind: str, how: str, *settings: Any) -> None:  # noqa: ANN401 - what ctypes passes as it is
        number = array("Q", (0,))
        done(quick(f"{kind}_{how}")(*settings, *lend(number)))
        self._keep(kind, number[0])

    def _keep(self, kind: str, key: int) -> None:
        # The number itself, and as `quick` functions take it.
        self.key = key
        self.number: c_uint64 = whole(self.key)
        self._kind = kind
        self._close: Callable[..., int] = quick(f"{kind}_close")

    def does(self, name: str, *settings: Any, refusal: str | None = None) -> None:  # noqa: ANN401 - what ctypes passes as it is
        """Have the library's function of this name for the kind work on the learner."""
        done(quick(f"{self._kind}_{name}")(self.number, *settings), self.key, refusal)

    def lent(self, formats: str) -> list[memoryview[Any]]:
        """Live views of the arrays that the library's `lend` tells of, one of each of these formats. They keep the learner."""
        places = self.places(len(formats))
        return [self.view(letter, places[2 * position], places[2 * position + 1]) for position, letter in enumerate(formats)]

    def places(self, count: int) -> array[int]:
        """Where so many arrays that the library's `lend` tells of lie, and how long each is, in turn."""
        places = array("Q", bytes(16 * count))
        done(quick(f"{self._kind}_lend")(self.number, *lend(places)))
        return places

    def view(self, letter: str, place: int, length: int) -> memoryview[Any]:
        if not length:
            return memoryview(array(letter))
        memory = (_KINDS[letter] * length).from_address(place)
        memory.learner = self
        return memoryview(memory).cast("B").cast(letter)  # type: ignore[call-overload]  # one of the letters of a view

    def save(self, path: FilePath) -> None:
        """Keep the learner in a file, which is replaced in one step."""
        done(quick(f"{self._kind}_save")(self.number, c_char_p(fsencode(path))))

    def __del__(self) -> None:
        # Without a number, `open` has refused.
        if hasattr(self, "_close"):
            self._close(self.number)

    def __deepcopy__(self, _: dict[int, Any]) -> Self:
        if self._kind not in _COPIED:
            self.__reduce__()
        number = array("Q", (0,))
        self.does("copy", *lend(number))
        return self.adopted(self._kind, number[0])

    def __reduce__(self) -> NoReturn:
        raise TypeError("a learner of the library can be neither copied nor pickled: save it and load it again")
