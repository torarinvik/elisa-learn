"""How the library learns, in the middle of a long call, that Python no longer wants it to go on."""

from __future__ import annotations

from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_int32, c_void_p
from typing import TYPE_CHECKING, Any, Final

if TYPE_CHECKING:
    from collections.abc import Callable, Generator

_GO_ON, _GIVE_UP = 0, 1
_ASKED: Final = CFUNCTYPE(c_int32, c_void_p)


class NativeListener(Structure):
    """`ElisaLearnListener`."""

    _fields_ = [("context", c_void_p), ("cancelled", _ASKED)]


# What a function that declares its parameters takes for a listener.
LISTENER: Final = POINTER(NativeListener)


def _answers(errors: list[BaseException]) -> Generator[int, None, None]:
    """Tell the library to go on until something raises, which is kept in `errors`.

    Nothing here raises by itself. Python handles a signal such as Ctrl-C as soon as it runs again, and a generator goes on
    within its `try`, whereas a function would lose the exception before it got that far. It has to be a loop of its own, as
    Python handles no signals within `yield from`.
    """
    try:
        while True:
            yield _GO_ON
    except GeneratorExit:
        return
    except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
        errors.append(error)
    while True:
        yield _GIVE_UP


class Listener:
    """Lets the library ask between pieces of one call, so that Ctrl-C ends it. Keep it until the call has returned."""

    __slots__ = ("_errors", "native")

    def __init__(self) -> None:
        self._errors: list[BaseException] = []
        answers = _answers(self._errors)
        next(answers)
        # The library calls `send` itself, as a function of Python's would lose a signal that arrived before.
        self.native = NativeListener(None, _ASKED(answers.send))

    def lent(self) -> Any:  # noqa: ANN401 - what ctypes passes as it is
        return byref(self.native)

    def keep(self, error: BaseException) -> None:
        """Raise this once the call has returned. A callback that ends the call by itself says so here."""
        self._errors.append(error)

    def heeding(self, work: Callable[..., None]) -> Callable[..., int]:
        """A callback that does this with all it is given but the context, and ends the call where that raises."""
        def called(_: int | None, *arguments: Any) -> int:  # noqa: ANN401 - numbers and pointers
            try:
                work(*arguments)
            except BaseException as error:  # noqa: BLE001 - raised again once the library has returned
                self.keep(error)
                return _GIVE_UP
            return _GO_ON

        return called

    def raise_failure(self, earlier: BaseException | None = None) -> None:
        """Raise what ended the call, if anything did: `earlier`, which a callback raised, or what came between callbacks."""
        errors = self._errors if earlier is None else [earlier]
        if errors:
            raise errors[0]
