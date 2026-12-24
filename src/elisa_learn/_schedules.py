"""Learning-rate schedules for `fit`: each maps the pass number, from zero, to that pass's eta.

A schedule with an `observe(loss)` method also hears each pass's loss. The
rates are computed by Elisa Learn's library, in `src/training/schedules.elisa`.
"""

from __future__ import annotations

from ctypes import POINTER, c_double, c_int32, c_size_t, c_uint64
from functools import lru_cache
from operator import index
from typing import TYPE_CHECKING, Final

from . import _library_binding
from ._callers import Closed
from ._history import _min_delta

if TYPE_CHECKING:
    from collections.abc import Callable
    from ctypes import Array
    from typing import SupportsIndex

# The parameters of the library's functions, as elisa_learn.h declares them.
RATES: Final = {
    "step": (c_double, c_double, c_uint64, c_uint64),
    "exponential": (c_double, c_double, c_uint64),
    "cosine": (c_double, c_uint64, c_double, c_uint64),
    "linear": (c_double, c_uint64, c_double, c_uint64),
    "restarts": (c_double, c_uint64, c_double, c_uint64, c_uint64),
    "warmup": (c_uint64, c_uint64),
}
PLATEAUS: Final = {
    "begin": (POINTER(c_double), c_size_t, c_double, c_double, c_uint64, c_double, c_double),
    "observe": (POINTER(c_double), c_size_t, c_double),
}
_PLACES: Final = 8
# The first of them are the settings: the rate, the factor, the floor, the margin and the patience.
_SETTINGS: Final = 5


@lru_cache(maxsize=1)
def _rates() -> dict[str, Callable[..., float]]:
    return _library_binding.functions("rate_", RATES, c_double)


@lru_cache(maxsize=1)
def _plateaus() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("plateau_", PLATEAUS, c_int32)


def _count(value: SupportsIndex, name: str) -> int:
    count = index(value)
    if count <= 0:
        raise ValueError(f"{name} must be positive")
    return count


class RateSchedule:
    """A schedule whose rates depend on the pass number alone, so that all of them can be known beforehand."""

    __slots__ = ("_arguments", "_name")

    def __init__(self, name: str, *arguments: float) -> None:
        self._name, self._arguments = name, arguments

    def __call__(self, epoch: int) -> float:
        return _rates()[self._name](*self._arguments, epoch)

    def __repr__(self) -> str:
        return f"RateSchedule({self._name!r}, {', '.join(map(repr, self._arguments))})"


def foreseeable(schedule: Callable[[int], float]) -> bool:
    """Whether every rate of the schedule can be asked for before the first pass."""
    return foreseeable(schedule._schedule) if type(schedule) is _Warmup else type(schedule) is RateSchedule


def self_contained(schedule: Callable[[int], float]) -> bool:
    """Whether the schedule is one of these, which look at nothing but the pass number and the losses."""
    if type(schedule) is _Warmup:
        return self_contained(schedule._schedule)
    return type(schedule) in (RateSchedule, PlateauSchedule)


def step_decay(eta: float, factor: float, every: SupportsIndex) -> Callable[[int], float]:
    """eta, multiplied by factor after every `every` passes."""
    every = _count(every, "every")
    return RateSchedule("step", eta, factor, every)


def exponential_decay(eta: float, factor: float) -> Callable[[int], float]:
    """eta, multiplied by factor after each pass."""
    return RateSchedule("exponential", eta, factor)


def cosine_decay(eta: float, epochs: SupportsIndex, floor: float = 0.0) -> Callable[[int], float]:
    """eta falling along half a cosine to floor at pass `epochs`, and floor after it."""
    epochs = _count(epochs, "epochs")
    return RateSchedule("cosine", eta, epochs, floor)


def linear_decay(eta: float, epochs: SupportsIndex, floor: float = 0.0) -> Callable[[int], float]:
    """eta falling in a straight line to floor at pass `epochs`, and floor after it."""
    epochs = _count(epochs, "epochs")
    return RateSchedule("linear", eta, epochs, floor)


def cosine_restarts(eta: float, period: SupportsIndex, floor: float = 0.0,
                    growth: SupportsIndex = 1) -> Callable[[int], float]:
    """`cosine_decay` over `period` passes, starting again from eta each time it reaches floor.

    Each cycle lasts `growth` times as many passes as the one before it.
    """
    period, growth = _count(period, "period"), _count(growth, "growth")
    return RateSchedule("restarts", eta, period, floor, growth)


class _Warmup:
    __slots__ = ("_epochs", "_schedule")

    def __init__(self, schedule: Callable[[int], float], epochs: int) -> None:
        self._schedule = schedule
        self._epochs = epochs

    def __call__(self, epoch: int) -> float:
        return self._schedule(epoch) * _rates()["warmup"](self._epochs, epoch)

    @property
    def observe(self) -> Callable[[float], None]:
        return self._schedule.observe  # type: ignore[attr-defined]  # a schedule that hears no loss has none here either


def warmup(schedule: Callable[[int], float], epochs: SupportsIndex) -> Callable[[int], float]:
    """Scale up over the first `epochs` passes and preserve schedule feedback."""
    return _Warmup(schedule, _count(epochs, "epochs"))


class PlateauSchedule(Closed):
    """eta, multiplied by factor whenever the observed loss stops improving for `patience` passes.

    `fit` calls observe(loss) after each pass with the validation loss
    when it has validation data, and the training loss otherwise. The
    schedule keeps what it has seen, so each fit takes a new one.
    """

    def __init__(self, eta: float, factor: float, patience: int, floor: float, min_delta: float) -> None:
        # The library's own state: the rate, factor, floor, margin, patience, passes waited, best loss and
        # whether there is one.
        self._state: Array[c_double] = (c_double * _PLACES)()
        self._call("begin", eta, factor, patience, floor, min_delta)

    def _call(self, name: str, *arguments: float) -> None:
        status = _plateaus()[name](self._state, _PLACES, *arguments)
        if status:
            raise ValueError(_library_binding.explained(status))

    def __copy__(self) -> PlateauSchedule:
        copied = type(self).__new__(type(self))
        copied._state = type(self._state).from_buffer_copy(self._state)
        return copied

    def __deepcopy__(self, memo: dict[int, object]) -> PlateauSchedule:
        return self.__copy__()

    def __getstate__(self) -> bytes:
        return bytes(self._state)

    def __setstate__(self, state: bytes) -> None:
        self._state = (c_double * _PLACES).from_buffer_copy(state)

    def __repr__(self) -> str:
        return (f"PlateauSchedule(eta={self.eta!r}, factor={self.factor!r}, patience={self.patience}, "
                f"floor={self.floor!r}, min_delta={self.min_delta!r})")

    def _change(self, place: int, value: float) -> None:
        """Set one of the settings, which the library checks with the others. What was seen so far stays."""
        settings = list(self._state[:_SETTINGS])
        settings[place] = value
        eta, factor, floor, margin, patience = settings
        changed = PlateauSchedule(eta, factor, int(patience), floor, margin)
        self._state[:_SETTINGS] = changed._state[:_SETTINGS]

    @property
    def eta(self) -> float:
        """The rate of the next pass."""
        return self._state[0]

    @eta.setter
    def eta(self, value: float) -> None:
        self._change(0, value)

    @property
    def factor(self) -> float:
        """What eta is multiplied by."""
        return self._state[1]

    @factor.setter
    def factor(self, value: float) -> None:
        self._change(1, value)

    @property
    def floor(self) -> float:
        """What eta never falls below."""
        return self._state[2]

    @floor.setter
    def floor(self, value: float) -> None:
        self._change(2, value)

    @property
    def min_delta(self) -> float:
        """How far below the best a loss must fall to count as better."""
        return self._state[3]

    @min_delta.setter
    def min_delta(self, value: float) -> None:
        self._change(3, value)

    @property
    def patience(self) -> int:
        """How many passes without improvement lower eta."""
        return int(self._state[4])

    @patience.setter
    def patience(self, value: SupportsIndex) -> None:
        self._change(4, _count(value, "patience"))

    @property
    def best(self) -> float | None:
        """The lowest loss so far, or None before the first."""
        return self._state[6] if self._state[7] else None

    @property
    def waited(self) -> int:
        """How many passes in a row have not improved."""
        return int(self._state[5])

    def __call__(self, epoch: int) -> float:
        return self.eta

    def observe(self, loss: float) -> None:
        """Count a pass without improvement, and lower eta once `patience` of them follow each other."""
        self._call("observe", loss)


def reduce_on_plateau(eta: float, factor: float = 0.5, patience: SupportsIndex = 3, *, floor: float = 0.0,
                      min_delta: float = 0.0) -> PlateauSchedule:
    """A schedule that starts at eta and multiplies it by factor after `patience` passes without improvement.

    A pass improves when its loss falls more than min_delta below the
    best so far. min_delta must be finite and nonnegative. eta never
    falls below floor.
    """
    patience = _count(patience, "patience")
    if not 0 < factor < 1:
        raise ValueError("factor must lie between 0 and 1")
    if floor < 0:
        raise ValueError("floor must not be negative")
    return PlateauSchedule(eta, factor, patience, floor, _min_delta(min_delta))
