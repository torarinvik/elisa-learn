"""Environments that answer actions inside the library, so that one native call can take many turns."""

from __future__ import annotations

from array import array
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    addressof,
    byref,
    c_double,
    c_float,
    c_int32,
    c_uint32,
    c_uint64,
    c_void_p,
    cast,
)
from operator import index
from typing import TYPE_CHECKING, Final

from .._credit._buffers import flat
from .._handles import done
from .._library_binding import functions
from .._listener import Listener, NativeListener
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from ctypes import _CData, _Pointer
    from typing import SupportsIndex

    from typing_extensions import Buffer


class EnvironmentTurn(Structure):
    """One turn of every environment, `ElisaLearnTurn` in elisa_learn_policies.h."""

    _fields_ = [("number", c_uint64), ("environments", c_uint64), ("inputs", c_uint64), ("critics", c_uint64),
                ("actions", POINTER(c_uint32)), ("rewards", POINTER(c_double)), ("elapsed", POINTER(c_double)),
                ("ended", POINTER(c_uint32)), ("observations", POINTER(c_float))]


class _Environment(Structure):
    """`ElisaLearnEnvironment`."""

    _fields_ = [("context", c_void_p), ("answer", c_void_p)]


class _Recording(Structure):
    """`ElisaLearnRecording`."""

    _fields_ = [("observations", c_void_p), ("payoffs", c_void_p), ("ended", c_void_p),
                *((name, c_uint64) for name in ("turns", "environments", "inputs", "actions", "critics", "position"))]


class _HeardEnvironment(Structure):
    """`ElisaLearnHeardEnvironment`."""

    _fields_ = [("environment", _Environment), ("listener", NativeListener), ("pause", c_uint64), ("asked", c_uint64)]


# How many microseconds a native environment answers before the library asks Python again whether Ctrl-C was pressed.
_BRIEF: Final = 100_000
_Answer: Final = CFUNCTYPE(c_int32, c_void_p, POINTER(EnvironmentTurn))


class NativeEnvironment:
    """Environments that a native function answers for, which practise() takes many turns in without Python.

    answer is a function of a library that ctypes has loaded, or its
    address. It takes context and an `ElisaLearnTurn`, reads every
    environment's action there, and fills in the rewards, which episodes
    ended and what there is to see next. Anything but 0 ends the call.
    context is an address, or a ctypes object, which stays alive as long as
    this does. elisa_learn_policies.h has both declarations.
    """

    _pause = _BRIEF

    def __init__(self, answer: int | Callable[..., int], context: int | _CData | None = None) -> None:
        self._kept = answer, context
        place = context if context is None or isinstance(context, int) else addressof(context)
        self._hear(_Environment(place, answer if isinstance(answer, int)
                                else cast(answer, c_void_p)))  # type: ignore[arg-type]  # a function that ctypes made

    def _hear(self, environment: _Environment) -> None:
        """Answer as `environment` does, and let Ctrl-C end the call before a turn."""
        self._heard, self._native = _HeardEnvironment(environment, pause=self._pause), _Environment()
        self._listen()
        functions("environment_", {"heard": (POINTER(_HeardEnvironment), POINTER(_Environment))}, c_int32)["heard"](
            byref(self._heard), byref(self._native))

    def _listen(self) -> None:
        self._listener = Listener()
        self._heard.listener = self._listener.native

    @property
    def address(self) -> int:
        """Where the library finds this environment."""
        return addressof(self._native)

    def raise_failure(self) -> None:
        """Raise what ended the latest call, if it was an exception."""
        listener = self._listener
        self._listen()
        listener.raise_failure()


class PythonEnvironment(NativeEnvironment):
    """Environments that a Python function answers for: the exception, in which every turn runs Python.

    answer(turn) gets an EnvironmentTurn to read and fill in, as a native
    function would. What it raises ends the call and is raised there.
    """

    # A signal that arrives while the library works would be lost as `answered` begins, so the listener comes first each time.
    _pause = 0

    def __init__(self, answer: Callable[[EnvironmentTurn], object]) -> None:
        def answered(_context: int | None, turn: _Pointer[EnvironmentTurn]) -> int:
            try:
                answer(turn.contents)
            except BaseException as error:  # noqa: BLE001 - raised again where practise() was called
                self._listener.keep(error)
                return 1
            return 0

        super().__init__(_Answer(answered))


def _doubles(values: Buffer | Iterable[float]) -> array[float]:
    """A flat copy of numbers, whatever the shape of the buffer they are in."""
    try:
        view = as_view(values)  # type: ignore[arg-type]  # a TypeError says that it is no buffer
    except TypeError:
        return array("d", values)  # type: ignore[arg-type]  # what is no buffer is iterable
    return array("d", view.cast("B").cast(view.format) if view.ndim > 1 else view)  # type: ignore  # the view's own format


class RecordedEnvironment(NativeEnvironment):
    """Environments that show the same frames whatever is done, and pay what each action would have earned.

    observations has shape (turns, environments, inputs), payoffs (turns,
    environments, actions), and ended, where it is given, (turns,
    environments) and is true where an episode ends with that turn's action.
    After the last turn comes the first again, also from one call to the
    next. A learner with several critics needs payoffs of shape (turns,
    environments, critics, actions).
    """

    def __init__(self, observations: Buffer, payoffs: Buffer | Iterable[float], ended: Iterable[bool] | None = None, *,
                 turns: SupportsIndex, environments: SupportsIndex = 1, critics: SupportsIndex = 1) -> None:
        turns, environments, critics = map(index, (turns, environments, critics))
        if min(turns, environments, critics) < 1:
            raise ValueError("turns, environments and critics must be positive")
        shown, rows = array("f", flat(observations, "observations")), turns * environments
        paid = _doubles(payoffs)
        marks = None if ended is None else array("I", map(bool, ended))
        inputs, odd = divmod(len(shown), rows)
        actions, left = divmod(len(paid), rows * critics)
        if odd or left or not inputs or not actions or marks is not None and len(marks) != rows:
            raise ValueError("observations, payoffs and ended need a row for each environment in every turn")
        self._buffers = shown, paid, marks
        places = (None if buffer is None else buffer.buffer_info()[0] for buffer in self._buffers)
        self._recording = _Recording(*places, turns, environments, inputs, actions, critics, 0)
        environment = _Environment()
        begin = functions("recording_", {"begin": (POINTER(_Recording), POINTER(_Environment))}, c_int32)["begin"]
        done(begin(byref(self._recording), byref(environment)))
        self._hear(environment)

    @property
    def position(self) -> int:
        """The turn whose frames were shown last."""
        return self._recording.position


def turns_taken(gained: array[float], turns: int, environments: int) -> memoryview[float]:
    """The rewards of the turns that were taken, a live view of shape (turns, environments)."""
    taken = memoryview(gained)[:turns * environments]
    return taken.cast("B").cast("d", (turns, environments)) if turns else taken  # type: ignore[return-value]  # FP64 alike
