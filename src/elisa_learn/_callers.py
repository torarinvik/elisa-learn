"""What a caller adds or writes that the library cannot see. It is refused where it would otherwise be ignored."""

from __future__ import annotations

from array import array
from functools import lru_cache
from typing import TYPE_CHECKING, Any, ClassVar, Generic, NoReturn, TypeVar

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

Key = TypeVar("Key")
Value = TypeVar("Value")
Kept = TypeVar("Kept")


def own_methods(value: object, kind: type, names: Iterable[str]) -> list[str]:
    """Which of these methods of `kind` the value has another version of, from its class or put on it alone."""
    alone = getattr(value, "__dict__", {})
    if type(value) is kind and alone.keys().isdisjoint(names):
        return []
    return [name for name in names if name in alone or getattr(type(value), name, None) is not getattr(kind, name)]


def refuse_own(value: object, kind: type, names: Iterable[str], instead: str) -> None:
    """Refuse a value whose own methods the library would pass over, and say what to do instead."""
    if not isinstance(value, kind):
        raise TypeError(f"expected a {kind.__name__}, not a {type(value).__name__}: {instead}")
    own = own_methods(value, kind, names)
    if own:
        raise TypeError(f"the library would not call {type(value).__name__}'s own {', '.join(own)}: {instead}")


class Closed:
    """What keeps its state in the library, and takes no attribute that it does not have: assigning one would change nothing.

    A class of the package names in its body, with their types, the public attributes that it assigns. Private ones are
    free, and so is whatever a caller's own class assigns.
    """

    __slots__ = ()
    _settable: ClassVar[frozenset[str] | None] = frozenset()

    def __init_subclass__(cls, **options: object) -> None:
        super().__init_subclass__(**options)
        own = cls.__module__.partition(".")[0] == __name__.partition(".")[0]
        cls._settable = frozenset(getattr(cls, "__annotations__", ())) | (cls._settable or frozenset()) if own else None

    def __setattr__(self, name: str, value: object) -> None:
        known = self._settable
        if name[0] != "_" and known is not None and name not in known and not hasattr(type(self), name):
            raise AttributeError(f"a {type(self).__name__} has no {name} to set, and would not heed it")
        object.__setattr__(self, name, value)


class Uncopied:
    """What `copy.copy` would tear apart: the copy would share this one's numbers, yet count, grow or remember on its own.

    Either would then go on from numbers that the other has changed. A class says in `_own_copy` how to get one that
    is independent.
    """

    __slots__ = ()
    _own_copy: ClassVar[str]

    def __copy__(self) -> NoReturn:
        kind = type(self).__name__
        raise TypeError(f"copy.copy of a {kind} would share its numbers but not what it keeps about them: "
                        f"use the {kind} itself, or {self._own_copy} for an independent one")


def sharing(value: Kept) -> Kept:
    """Another object with the same attributes, for a caller that at once gives it numbers of its own."""
    other = type(value).__new__(type(value))
    other.__dict__.update(value.__dict__)
    return other


@lru_cache(maxsize=None)
def _taken_kind(kind: type) -> type:
    """A kind of object that is still a `kind`, and of which every use says where what it had is now."""
    def refuse(holder: object, name: str, *_: object) -> Any:  # noqa: ANN401 - it answers nothing
        if name == "__class__":
            return kind
        raise RuntimeError(object.__getattribute__(holder, "__dict__")["where"])

    def show(holder: object) -> str:
        return f"<{kind.__name__}: {object.__getattribute__(holder, '__dict__')['where']}>"

    return type(kind.__name__, (kind,), {"__slots__": (), "__module__": kind.__module__, "__getattribute__": refuse,
                                         "__setattr__": refuse, "__delattr__": refuse, "__repr__": show})


def take_from(value: object, where: str) -> None:
    """Leave a value empty whose numbers somebody else has taken over. Every later use of it says `where` they are."""
    kind = _taken_kind(type(value))
    value.__dict__.clear()
    value.__dict__["where"] = where
    object.__setattr__(value, "__class__", kind)


class Gone:
    """An attribute that a class no longer has, which can be neither read nor set."""

    def __init__(self, instead: str) -> None:
        self._instead = instead

    def __set_name__(self, owner: type, name: str) -> None:
        self._name = f"{owner.__name__}.{name}"

    def __get__(self, holder: object, owner: type | None = None) -> Gone:
        if holder is None:
            return self
        raise AttributeError(f"{self._name} is gone: {self._instead}")

    def __set__(self, holder: object, value: object) -> NoReturn:
        raise AttributeError(f"{self._name} is gone: {self._instead}")


def _refused(name: str) -> Callable[..., NoReturn]:
    def refuse(shown: Any, *_: object, **__: object) -> NoReturn:  # noqa: ANN401 - either of the two kinds below
        raise TypeError(f"these numbers are a copy, and writing into it changes nothing: {shown.instead}")

    refuse.__name__ = name
    return refuse


class ShownDict(dict[Key, Value] if TYPE_CHECKING else dict, Generic[Key, Value]):
    """Numbers by name as they were when the caller asked. A copy of it is a dict that may be written."""

    __slots__ = ("instead",)

    def __init__(self, values: Iterable[tuple[Key, Value]], instead: str) -> None:
        super().__init__(values)
        self.instead = instead

    def __reduce__(self) -> tuple[Callable[..., dict[Key, Value]], tuple[dict[Key, Value]]]:
        return dict, (dict(self),)


class ShownList(list[Value] if TYPE_CHECKING else list, Generic[Value]):
    """Numbers in a row as they were when the caller asked. A copy of it is a list that may be written."""

    __slots__ = ("instead",)

    def __init__(self, values: Iterable[Value], instead: str) -> None:
        super().__init__(values)
        self.instead = instead

    def __reduce__(self) -> tuple[Callable[..., list[Value]], tuple[list[Value]]]:
        return list, (list(self),)


class ShownArray(array):  # type: ignore[type-arg]  # an array takes no type as it runs before Python 3.12
    """Numbers side by side as they were when the caller asked. A copy or a slice of it is an array that may be written."""

    instead: str

    def __new__(cls, values: array[float], instead: str) -> ShownArray:
        shown = super().__new__(cls, values.typecode, values)
        shown.instead = instead
        return shown

    def __reduce_ex__(self, _: object) -> tuple[Callable[..., array[float]], tuple[str, bytes]]:
        return array, (self.typecode, self.tobytes())


for _kind, _names in ((ShownDict, "__setitem__ __delitem__ __ior__ clear pop popitem setdefault update"),
                      (ShownList, "__setitem__ __delitem__ __iadd__ __imul__ append clear extend insert pop remove reverse sort"),
                      (ShownArray, "__setitem__ __delitem__ __iadd__ __imul__ append byteswap clear extend frombytes fromfile fromlist insert pop "
                                   "remove reverse")):
    for _name in _names.split():
        setattr(_kind, _name, _refused(_name))
