"""The buffers of layers whose memory the library owns, which programs use as they use an array."""

from __future__ import annotations

from array import array
from ctypes import Array, c_float
from functools import lru_cache
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Iterator


class LiveValues:
    """FP32 values in the library's memory, of a number that never changes.

    Reading and writing go straight to the network. Everything that gives a new
    array where an `array` does, such as `values[:]`, `values * 2` and
    `copy.copy(values)`, gives one here too, which no longer follows the network.
    """

    typecode, itemsize = "f", 4

    # The same memory as a memoryview, whose slices are live too. It keeps the memory for as long as it is held.
    view: memoryview[float]

    def __new__(cls, typecode: str, values: Any = ()) -> Any:  # noqa: ANN401 - what an array takes
        # `type(values)("f", others)` makes an array, as it does for one.
        return array(typecode, values)

    def __getitem__(self, place: Any) -> Any:  # noqa: ANN401 - a number, or an array for a slice
        return array("f", self.view[place].tobytes()) if type(place) is slice else self.view[place]

    def __setitem__(self, place: Any, values: Any) -> None:  # noqa: ANN401 - as an array takes them
        if type(place) is slice:
            given = values.view if isinstance(values, LiveValues) else values
            if type(given) is not array and type(given) is not memoryview:
                raise TypeError(f"can only assign array (not {type(values).__name__!r}) to array slice")
            self.view[place] = given
        else:
            self.view[place] = values

    def __iter__(self) -> Iterator[float]:
        return iter(self.view)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, LiveValues):
            return self.view == other.view
        return self.view == other if isinstance(other, (array, memoryview)) else NotImplemented

    __hash__ = None  # type: ignore[assignment]  # as an array has none

    def __copy__(self) -> array[float]:
        return self[:]

    def __deepcopy__(self, _memo: dict[int, Any]) -> array[float]:
        return self[:]

    def __reduce__(self) -> tuple[Any, ...]:
        return array, ("f", self.tolist())

    def __add__(self, other: Any) -> array[float]:  # noqa: ANN401 - as an array takes it
        return self[:] + (other[:] if isinstance(other, LiveValues) else other)

    def __radd__(self, other: Any) -> array[float]:  # noqa: ANN401 - as an array takes it
        return other + self[:]

    def __mul__(self, times: int) -> array[float]:
        return self[:] * times

    __rmul__ = __mul__

    def __repr__(self) -> str:
        return repr(self[:])

    def tolist(self) -> list[float]:
        return self.view.tolist()

    def tobytes(self) -> bytes:
        return self.view.tobytes()


@lru_cache(maxsize=512)
def _kind(length: int) -> type[Any]:
    return type("LiveValues", (LiveValues, Array), {"_type_": c_float, "_length_": length})


def live(view: memoryview[float]) -> LiveValues:
    """What a layer shows of this memory, which stays for as long as it is held."""
    values = _kind(len(view)).from_buffer(view)
    values.view = view
    return values


def as_view(values: Any) -> memoryview[float]:  # noqa: ANN401 - any buffer
    """`memoryview(values)`, where live values keep the format that arrays have."""
    return values.view if isinstance(values, LiveValues) else memoryview(values)
