"""Whether something is still being learned."""

from __future__ import annotations

from array import array
from ctypes import CFUNCTYPE, POINTER, Structure, byref, c_double, c_int32, c_uint32, c_uint64, c_void_p
from typing import TYPE_CHECKING, Any, Final, Literal, NamedTuple, overload

from .._callers import Closed, own_methods, refuse_own
from .._credit._buffers import flat
from .._handles import Handle, done
from .._library_calls import fields, lend, quick, real, sizing, whole
from .._listener import ASKED, Listener

SETTLE = 50
# The methods that say how errors go, and where the library looks for what they answer.
_MEASURED: Final = {"progress": "progress", "error": "error_now", "noise": "noise", "count": "count"}
VERDICTS: Final[tuple[Verdict, Verdict, Verdict]] = ("learn", "preserve", "doubt")

if TYPE_CHECKING:
    from collections.abc import Hashable, Iterable, Iterator

    from typing_extensions import Self

    from .._types import FilePath, Numbers

    Verdict = Literal["learn", "preserve", "doubt"]


class _Course(Structure):
    """`ElisaLearnErrorCourse`."""

    _fields_ = [*fields(c_double, "progress", "error_now", "noise"), ("count", c_uint64)]


_JUDGED = CFUNCTYPE(c_int32, c_void_p, c_uint64, POINTER(_Course))


class _Judge(Structure):
    """`ElisaLearnCourseJudge`."""

    _fields_ = [("context", c_void_p), ("judged", _JUDGED), ("cancelled", ASKED), *fields(c_uint32, "heard", "reserved")]


class _Measures(NamedTuple):
    progress: float
    error: float
    noise: float
    count: float


class LearningProgress(Closed):
    """How fast each kind of error is falling.

    For every key, such as a context or an objective, it keeps a quick
    average of the errors and a slow one. Progress is how far the quick one is
    below the slow one, less what noise alone would account for, so errors
    that only jump about make none. Give it errors on things that were not
    just learned from: those made before learning from them, or on examples
    kept back.

    A class of yours may override progress(), error(), noise() and count().
    What learns from the record goes by those too, and asks each time that it
    looks, so they cannot take in errors themselves.
    """
    # Whether the library is asking for numbers right now.
    _asking = False

    def __init__(self, *, quick: float = 0.1, slow: float = 0.01, confidence: float = 2.5) -> None:
        try:
            self._handle = Handle("progress", real(quick), real(slow), real(confidence))
        except ValueError as error:
            raise ValueError("LearningProgress needs 0 < slow < quick <= 1 and a confidence of at least zero") from error
        # The library knows a context by the place of its key here.
        self._places: dict[Hashable, int] = {}

    @classmethod
    def load(cls, path: FilePath, keys: Iterable[Hashable]) -> Self:
        """The record that a file holds. The file does not name the contexts: `keys` are those of the record when it was saved."""
        progress = cls.__new__(cls)
        progress._handle = Handle.load("progress", path)
        names = tuple(keys)
        progress._places = dict(zip(names, range(len(names))))
        if max(progress._seen(), default=-1) >= len(names):
            raise ValueError("the record has seen more contexts than there are keys")
        return progress

    def save(self, path: FilePath) -> None:
        """Keep the record in a file, for load(). Keep `keys` too."""
        self._handle.save(path)

    @property
    def keys(self) -> tuple[Hashable, ...]:
        """Every key that was asked about, in the order that load() needs."""
        return tuple(self._places)

    def _seen(self) -> array[int]:
        found = array("Q", bytes(8 * sizing("progress_seen")(self._handle.number)))
        done(quick("progress_contexts")(self._handle.number, *lend(found)))
        return found

    def _context(self, key: Hashable) -> object:
        """What stands for a key in the library."""
        return whole(self._places.setdefault(key, len(self._places)))

    def _measures(self, key: Hashable) -> _Measures:
        found = array("d", bytes(32))
        done(quick("progress_measure")(self._handle.number, self._context(key), *lend(found)))
        return _Measures(*found)

    def observe(self, errors: float | Numbers, key: Hashable = None) -> float:
        """Take in one error or several in a row, and return the progress."""
        self._refuse_while_asking()
        values = array("f", [errors]) if isinstance(errors, (int, float)) else flat(errors)
        done(quick("progress_take")(self._handle.number, self._context(key), *lend(values)))
        return self.progress(key)

    def progress(self, key: Hashable = None) -> float:
        """How far the error has fallen of late, or zero."""
        return self._measures(key).progress

    def error(self, key: Hashable = None) -> float | None:
        """The error now, or None where there was none yet."""
        found = self._measures(key)
        return found.error if found.count else None

    def noise(self, key: Hashable = None) -> float:
        """The standard deviation of the errors around their course."""
        return self._measures(key).noise

    def count(self, key: Hashable = None) -> int:
        """How many errors were taken in."""
        return int(self._measures(key).count)

    def __iter__(self) -> Iterator[Hashable]:
        return map(self.keys.__getitem__, self._seen())

    def verdict(self, key: Hashable = None, *, low: float, settle: int = SETTLE) -> Verdict:
        """What the errors call for.

        "learn" while there is progress or too little has been seen to tell,
        "preserve" where the error is at most `low`, and "doubt" where it is
        higher and not falling: it may be noise, or more than the learner can hold.
        """
        found = array("I", (0,))
        done(self.told("progress_judge", self._handle.number, self._context(key), real(low), whole(settle), out=lend(found)))
        return VERDICTS[found[0]]

    def _refuse_while_asking(self) -> None:
        if self._asking:
            raise RuntimeError("a LearningProgress cannot learn while something asks how its errors go")

    def told(self, name: str, *arguments: object, out: tuple[object, ...]) -> int:
        """Call a function of the library's that goes by this record, or by the methods of a class of the caller's own."""
        self._refuse_while_asking()
        own = own_methods(self, LearningProgress, _MEASURED)
        if not own:
            return quick(name)(*arguments, *out)
        listener, keys = Listener(), self.keys

        def judged(context: int, found: Any) -> None:  # noqa: ANN401 - a pointer to a _Course
            for measure in own:
                setattr(found.contents, _MEASURED[measure], getattr(self, measure)(keys[context]) or 0)

        judge = _Judge(None, _JUDGED(listener.heeding(judged)), listener.native.cancelled, 1)
        self._asking = True
        try:
            status = quick(f"{name}_by")(*arguments, byref(judge), *out)
        finally:
            self._asking = False
        listener.raise_failure()
        return status


class SharedProgress:
    """The attribute `progress` of what learns from a record: a LearningProgress, which the library reads by itself."""

    @overload
    def __get__(self, holder: None, owner: type) -> SharedProgress: ...

    @overload
    def __get__(self, holder: object, owner: type) -> LearningProgress: ...

    def __get__(self, holder: object, owner: type) -> SharedProgress | LearningProgress:
        return self if holder is None else holder._progress  # type: ignore[attr-defined]  # __set__ has put it there

    def __set__(self, holder: object, progress: LearningProgress) -> None:
        refuse_own(progress, LearningProgress, ("observe", "verdict"),
                   "do your own work before observe(), and override progress(), error() or count(), which a verdict goes by")
        holder._progress = progress  # type: ignore[attr-defined]  # each holder has room for it
