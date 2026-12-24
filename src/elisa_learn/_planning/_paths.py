"""The library's search for the best path through what a successor predictor expects."""

from __future__ import annotations

from array import array
from ctypes import (
    CFUNCTYPE,
    POINTER,
    Structure,
    byref,
    c_double,
    c_float,
    c_int32,
    c_int64,
    c_uint32,
    c_uint64,
    c_void_p,
    memmove,
)
from functools import lru_cache
from math import isfinite
from typing import TYPE_CHECKING, Any, NamedTuple

from .._library_binding import explained, functions, lent
from .._listener import LISTENER, Listener

if TYPE_CHECKING:
    from collections.abc import Callable, Hashable, Iterable
    from ctypes import _Pointer

    from .._types import Dynamics
    from ..networks._dense_network import DenseNetwork

    Features = tuple[float, ...]
    Path = tuple[int, ...]

_NUMBERS, _REALS = POINTER(c_uint64), POINTER(c_double)
_NONFINITE = 2


class PlannedSuccessor(NamedTuple):
    """The selected path, its final prediction, and the search work used to find it."""

    actions: tuple[int, ...]
    features: tuple[float, ...]
    predictions: tuple[tuple[float, ...], ...]
    score: float
    terminal: bool
    evaluations: int
    imagined_steps: int


class SuccessorRule(Structure):
    """`ElisaLearnSuccessorRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "momentum", "second_decay", "epsilon")),
                ("adam", c_uint32), ("threads", c_uint32)]


class _Aim(Structure):
    """`ElisaLearnSuccessorAim`."""

    _fields_ = [*((name, c_uint64) for name in ("features", "actions", "width", "horizon", "budget")),
                ("queueing", c_uint32), ("meeting", c_uint32)]


class _Path(Structure):
    """`ElisaLearnSuccessorPath`."""

    _fields_ = [("actions", _NUMBERS), ("predictions", _REALS), ("count", c_uint64), ("score", c_double),
                ("terminal", c_uint64), ("evaluations", c_uint64), ("imagined", c_uint64)]


class _Callbacks(Structure):
    """`ElisaLearnSuccessorJudge`."""

    _fields_ = [("context", c_void_p),
                ("menu", CFUNCTYPE(c_int64, c_void_p, _REALS, _NUMBERS, c_uint64, _NUMBERS)),
                ("judge", CFUNCTYPE(c_int64, c_void_p, _REALS, _NUMBERS, c_uint64, _REALS)),
                ("state", CFUNCTYPE(c_int64, c_void_p, _REALS)),
                ("look", CFUNCTYPE(c_int64, c_void_p, _REALS, _REALS)),
                ("planned", CFUNCTYPE(None, c_void_p, POINTER(_Path)))]


# The callbacks after the context that they are handed.
_KINDS: Any = _Callbacks._fields_[1:]


class Judge:
    """What a caller's functions say of the paths that the library's search asks about. What one of them raises ends it."""

    def __init__(self, observation: tuple[float, ...], features: int, inputs: int, *,
                 menu: Callable[[Features, Path], Path], score: Callable[[Features, Path], float],
                 terminal: Callable[[Features, Path], Any] | None, state_key: Callable[[Features], Hashable] | None,
                 look: Callable[[Features], Iterable[float]] | None) -> None:
        self._start, self._features, self._inputs = observation, features, inputs
        self._menu, self._score, self._terminal, self._state_key, self._observation = menu, score, terminal, state_key, look
        # States are numbered in the order they are first reached.
        self._states: dict[Hashable, int] = {} if state_key is None else {state_key(observation): 0}
        self.error: BaseException | None = None
        self.plan: PlannedSuccessor | None = None
        self.callbacks = _Callbacks(None, *(kind(self._careful(work)) for (_, kind), work in zip(
            _KINDS, (self._possible, self._judged, self._state, self._look, self._planned))))

    def _careful(self, work: Callable[..., int | None]) -> Callable[..., int | None]:
        def called(_: int | None, *arguments: object) -> int | None:
            try:
                return work(*arguments)
            except BaseException as error:  # noqa: BLE001 - raised again once the search has ended
                self.error = error
                return -1

        return called

    def _possible(self, observation: _Pointer[c_double], path: _Pointer[c_uint64], count: int,
                  actions: _Pointer[c_uint64]) -> int:
        # What the caller gave as the start may hold more than numbers of its own.
        seen = tuple(observation[:self._inputs]) if count else self._start
        menu = array("Q", self._menu(seen, tuple(path[:count]) if count else ()))
        memmove(actions, menu.tobytes(), 8 * len(menu))
        return len(menu)

    def _judged(self, features: _Pointer[c_double], path: _Pointer[c_uint64], count: int,
                worth: _Pointer[c_double]) -> int:
        expected, taken = tuple(features[:self._features]), tuple(path[:count])
        value = float(self._score(expected, taken))
        if not isfinite(value):
            raise ValueError("score must return a finite number")
        worth[0], worth[1] = value, self._terminal is not None and bool(self._terminal(expected, taken))
        return 0

    def _state(self, features: _Pointer[c_double]) -> int:
        if self._state_key is None:
            return -1
        return self._states.setdefault(self._state_key(tuple(features[:self._features])), len(self._states))

    def _look(self, features: _Pointer[c_double], observation: _Pointer[c_double]) -> int:
        seen = features[:self._features]
        if self._observation is not None:
            seen = self._observation(tuple(seen))
        packed = array("d", seen)
        if len(packed) != self._inputs:
            raise ValueError("imagined observations must match the predictor's inputs")
        memmove(observation, packed.tobytes(), 8 * len(packed))
        return 0

    def _planned(self, plan: _Pointer[_Path]) -> None:
        found, width = plan.contents, self._features
        flat = found.predictions[:found.count * width]
        predictions = tuple(tuple(flat[start:start + width]) for start in range(0, len(flat), width))
        self.plan = PlannedSuccessor(tuple(found.actions[:found.count]), predictions[-1], predictions, found.score,
                                     bool(found.terminal), found.evaluations, found.imagined)


@lru_cache(maxsize=1)
def _library() -> dict[str, Callable[..., int]]:
    counts, cells, reals = (_NUMBERS, c_uint64), (POINTER(c_float), c_uint64), (_REALS, c_uint64)
    return functions("successor_", {"plan_heard": (*counts, *cells, POINTER(SuccessorRule), POINTER(_Aim), *reals, *counts, *reals, *reals,
                                             POINTER(_Callbacks), LISTENER)}, c_int32)


def rule_of(timing: Dynamics) -> SuccessorRule:
    """How a predictor integrates, which learns nothing here."""
    return SuccessorRule(timing["dt"], timing["tau_m"], timing["tau_r"], 0.0, 0.0, 0.999, 1e-8, 0, 1)


def best_path(network: DenseNetwork, timing: Dynamics, judge: Judge, observation: array[float], *, features: int,
              actions: int, catalog: array[float], correction: tuple[array[int], array[float]], width: int,
              horizon: int, budget: int, queueing: bool, meeting: bool) -> PlannedSuccessor | None:
    """The best path that a search finds, or None where nothing can be done."""
    aim = _Aim(features, actions, width, horizon, budget, queueing, meeting)
    listener = Listener()
    status = _library()["plan_heard"](*network._network, byref(rule_of(timing)), byref(aim), *lent(catalog, c_double, "d"),
                                      *lent(correction[0], c_uint64, "Q"), *lent(correction[1], c_double, "d"),
                                      *lent(observation, c_double, "d"), byref(judge.callbacks), listener.lent())
    listener.raise_failure(judge.error)
    if status == _NONFINITE:
        raise FloatingPointError("predictor produced nonfinite features during planning")
    if status:
        raise RuntimeError(f"the search was refused: {explained(status)}")
    return judge.plan
