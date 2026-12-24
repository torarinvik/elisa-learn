"""Learning to act from whole rollouts, recorded and taught by Elisa Learn's C library."""

from __future__ import annotations

import os
from array import array
from ctypes import (
    POINTER,
    Structure,
    byref,
    c_char_p,
    c_double,
    c_float,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    c_void_p,
)
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from .. import _library_binding
from .._arguments import _thread_count
from .._callers import Closed, Uncopied
from .._library_calls import lend, quick
from ._dense_network import _CANCELLED, NetworkError
from .._live import as_view

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from typing_extensions import Buffer, Unpack

    from .._reward._environment import NativeEnvironment
    from .._types import Borrowed, LessonRule
    from ._dense_network import DenseNetwork

_COUNTS: Final = (POINTER(c_uint64), c_size_t)
_CHOICES: Final = (POINTER(c_uint32), c_size_t)
_CELLS: Final = (POINTER(c_float), c_size_t)
_RECORD: Final = (*_COUNTS, *_CHOICES, *_CELLS)
_NETWORK: Final = (*_COUNTS, *_CELLS)
# How long the counts are, and which of them holds the frames so far.
_COUNT, _FRAMES = 13, 6
_FIRST_ROOM: Final = 16
_NONE: Final = lend(array("f"))
_KINDS: Final = {"f": c_float, "I": c_uint32, "Q": c_uint64}


class Rule(Structure):
    """`ElisaLearnRolloutRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum",
                                                "second_decay", "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved"))]


class Aims(Structure):
    """`ElisaLearnRolloutAims`."""

    _fields_ = [*((name, c_float) for name in ("discount", "reach", "entropy", "guess", "limit")),
                *((name, c_uint32) for name in ("even", "continuing", "seed"))]


# The parameters of each function, as elisa_learn_policies.h declares them. All of them answer a status.
SIGNATURES: Final = {
    "sizes": (*_COUNTS, c_uint64, *_COUNTS, *_COUNTS),
    "begin": (*_RECORD, *_COUNTS, c_uint64, POINTER(Aims)),
    "move": (*_COUNTS, *_RECORD, *_RECORD),
    "start": (*_NETWORK, *_RECORD, POINTER(Rule), *_CELLS, *_CHOICES),
    "step": (*_NETWORK, *_RECORD, POINTER(Rule), *_CELLS, *_CELLS, *_CHOICES, *_CELLS, *_CHOICES),
    "learn": (*_NETWORK, *_RECORD, POINTER(Rule), c_uint64, POINTER(c_double), c_size_t),
    "practise": (*_NETWORK, *_RECORD, POINTER(Rule), c_void_p, c_uint64, c_uint64, POINTER(c_double), c_size_t, *_COUNTS,
                 POINTER(c_uint32)),
    "learn_by_traces": (*_NETWORK, *_RECORD, POINTER(Rule), *_CELLS, c_uint64, POINTER(c_double), c_size_t),
    "practise_by_traces": (*_NETWORK, *_RECORD, POINTER(Rule), *_CELLS, c_void_p, c_uint64, c_uint64, POINTER(c_double),
                           c_size_t, *_COUNTS, POINTER(c_uint32)),
    "save": (*_RECORD, c_char_p),
    "saved": (c_char_p, *_COUNTS, *_COUNTS),
    "load": (*_RECORD, c_char_p),
}


@lru_cache(maxsize=1)
def _functions() -> dict[str, Callable[..., int]]:
    return _library_binding.functions("rollout_", SIGNATURES, c_int32)


def _call(name: str, *arguments: object) -> None:
    status = _functions()[name](*arguments)
    if status:
        raise NetworkError(status, _library_binding.explained(status))


def _held(values: array[Any]) -> tuple[Borrowed, int]:
    return (_KINDS[values.typecode] * len(values)).from_buffer(values), len(values)


def _frames(values: Buffer) -> tuple[Borrowed, int]:
    """Lend float32 values for one call. Arrays, the common case, need no view of them first."""
    if type(values) is array and values.typecode == "f":
        return _held(values)
    return _library_binding.lent(values, c_float, "f")


def _seen(values: Buffer) -> tuple[Any, Any]:
    """The same for `step`."""
    if type(values) is array and values.typecode == "f":
        return lend(values)
    view = as_view(values)
    if view.format != "f" or not view.c_contiguous:
        raise TypeError("expected a contiguous float32 buffer")
    return lend(view.cast("B").cast("f")) if view.nbytes else _NONE


class RolloutReport(NamedTuple):
    """How one `learn` went: the reward per counted step, how undecided the choices were, the mean squared miss of the
    guesses of reward to come, and the share of choices that `clip` held back."""

    reward: float
    entropy: float
    miss: float
    held: float


class RolloutLearner(Uncopied, Closed):
    """Teach a `DenseNetwork` to act, from rollouts of as many environments as its batch.

    The network's last layer is linear, with one output for each action and
    one more that guesses the reward still to come. `start` and `step` give
    each environment's next action, and `learn` then teaches every layer
    from all the steps since `start`. The settings mean what they do in
    `PolicyTrainer`, which does the same for a `MultilayerGLE`, and the
    results are the same. The network keeps what its optimizer needs.

    The record is three arrays this object owns, and it grows with the
    rollout. Observations and rewards are contiguous float32 buffers.
    """

    _own_copy = "another that load()s what its save() wrote"

    network: DenseNetwork

    def __init__(self, network: DenseNetwork, *, dt: float, tau_m: float, tau_r: float, gamma: float = 0.99,
                 lambda_: float = 0.95, entropy: float = 0.01, value_weight: float = 0.5, clip: float | None = None,
                 normalize: bool = True, continuing: bool = False, seed: int = 0, threads: int | None = None) -> None:
        if not 0 <= seed < 2**32:
            raise ValueError("seed must be a nonnegative 32-bit integer")
        self.network = network
        self._timing = dt, tau_m, tau_r
        self._threads = _thread_count(threads)
        self._shown = byref(Rule(*self._timing, threads=self._threads, epsilon=1e-8))
        self._aims = Aims(gamma, lambda_, entropy, value_weight, 0.0 if clip is None else clip, normalize, continuing, seed)
        # What every call copies to have room for its actions.
        self._idle = array("I", bytes(4 * network.batch))
        self._make_room(_FIRST_ROOM)
        # How many frames the rollout before had.
        self._before = 0

    def _make_room(self, room: int) -> None:
        choices, cells = c_uint64(), c_uint64()
        _call("sizes", *self.network._lent_counts(), room, byref(choices), 1, byref(cells), 1)
        self._hold(choices.value, cells.value)
        _call("begin", *self._record, *self.network._lent_counts(), room, byref(self._aims))
        self._room = room

    def _move(self, room: int) -> None:
        """Carry on in a record with room for so many frames."""
        before = self._record
        self._make_room(room)
        _call("move", *self.network._lent_counts(), *before, *self._record)

    def _hold(self, choices: int, cells: int) -> None:
        self._counts, self._choices = array("Q", bytes(8 * _COUNT)), array("I", bytes(4 * choices))
        self._cells = array("f", bytes(4 * cells))
        self._record = (*_held(self._counts), *_held(self._choices), *_held(self._cells))
        self._bind()

    def _bind(self) -> None:
        """Lend the network and the record to every step from now on."""
        self._bound = self.network
        self._step = partial(quick("rollout_step"), *lend(self._bound._counts), *lend(self._bound._cells),
                             *lend(self._counts), *lend(self._choices), *lend(self._cells), self._shown)

    @property
    def steps(self) -> int:
        """How many steps the rollout has so far."""
        return max(self._counts[_FRAMES] - 1, 0)

    def start(self, observations: Buffer) -> array[int]:
        """Begin a rollout from rest with one frame, and return each environment's first action."""
        actions = self._idle[:]
        _call("start", *self.network._network, *self._record, self._shown, *_frames(observations), *_held(actions))
        return actions

    def step(self, rewards: Buffer, observations: Buffer, ended: Iterable[bool] | None = None, *,
             elapsed: Buffer | None = None) -> array[int]:
        """Record what the actions led to, and return each environment's next action.

        `ended` marks the environments whose episodes ended with this reward, and `elapsed` gives how many
        discounted steps each reward took.
        """
        if self._counts[_FRAMES] == self._room:
            self._move(2 * self._room)
        if self.network is not self._bound:
            self._bind()
        actions = self._idle[:]
        over = _NONE if ended is None else lend(array("I", map(bool, ended)))
        spans = _NONE if elapsed is None else _seen(elapsed)
        status = self._step(*_seen(rewards), *spans, *over, *_seen(observations), *lend(actions))
        if status:
            raise NetworkError(status, _library_binding.explained(status))
        return actions

    def learn(self, eta: float, *, passes: int = 1, weight_decay: float = 0.0, momentum: float | None = None,
              nesterov: bool = False, second_decay: float = 0.999, epsilon: float = 1e-8) -> RolloutReport:
        """Teach the network from the rollout, which is over then.

        The optional settings mean what they do in `DenseNetwork.train`. `momentum` is 0.9 by default where the
        network keeps moments.
        """
        if passes < 0:
            raise ValueError("passes is not negative")
        rule = self._rule(eta, weight_decay=weight_decay, momentum=momentum, nesterov=nesterov, second_decay=second_decay,
                          epsilon=epsilon)
        report, frames = (c_double * 4)(), self._counts[_FRAMES]
        _call("learn", *self.network._network, *self._record, byref(rule), passes, report, 4)
        # Rollouts of one length learn without moving the rates together first where the record has room for no more.
        if frames == self._before != self._room:
            self._move(frames)
        self._before = frames
        return RolloutReport(*report)

    def _rule(self, eta: float, *, weight_decay: float = 0.0, momentum: float | None = None, nesterov: bool = False,
              second_decay: float = 0.999, epsilon: float = 1e-8) -> Rule:
        moments = self.network._counts[4]
        carried = (0.9 if moments else 0.0) if momentum is None else momentum
        return Rule(*self._timing, eta, weight_decay, carried, second_decay, epsilon, nesterov, moments == 2, self._threads)

    def practise(self, environment: NativeEnvironment, rollouts: int, *, steps: int, eta: float, passes: int = 1,
                 **settings: Unpack[LessonRule]) -> tuple[RolloutReport, ...]:
        """Act for so many steps and learn from them, again and again, in the library. Returns every rollout's report.

        `environment` answers the actions, as in `PolicyTrainer.practise`, and the settings are those of `learn`. There
        are fewer reports where the environment ended a rollout.
        """
        if min(rollouts, steps, passes) < 1:
            raise ValueError("rollouts, steps and passes must be positive")
        if self._room != steps + 1 and self._counts[_FRAMES] <= steps + 1:
            self._move(steps + 1)
        rule, completed, reports = self._rule(eta, **settings), c_uint64(), array("d", bytes(32 * rollouts))
        found = (c_double * len(reports)).from_buffer(reports)
        status = _functions()["practise"](*self.network._network, *self._record, byref(rule), environment.address, steps,
                                          passes, found, len(found), byref(completed), 1, None)
        environment.raise_failure()
        if status not in (0, _CANCELLED):
            raise NetworkError(status, _library_binding.explained(status))
        return tuple(RolloutReport(*reports[4 * turn:4 * turn + 4]) for turn in range(completed.value))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint of the rollout. Save the network beside it."""
        _call("save", *self._record, os.fsencode(path))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from the rollout at `path`, with its aims, over a network that has carried on from its own checkpoint."""
        name, choices, cells = os.fsencode(path), c_uint64(), c_uint64()
        _call("saved", name, byref(choices), 1, byref(cells), 1)
        before = self._counts, self._choices, self._cells, self._record
        self._hold(choices.value, cells.value)
        try:
            _call("load", *self._record, name)
            if self._counts[:5] != before[0][:5]:
                raise ValueError("the checkpoint holds a rollout of a network of another shape")
        except ValueError:
            self._counts, self._choices, self._cells, self._record = before
            self._bind()
            raise
        self._room = self._counts[5]
