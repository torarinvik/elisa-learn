"""Learning to act from whole rollouts, recorded and taught by Elisa Learn's C library."""

from __future__ import annotations

import os
from array import array
from ctypes import Structure, byref, c_char_p, c_double, c_float, c_uint32, c_void_p
from functools import partial
from typing import TYPE_CHECKING, Any, Final, NamedTuple

from .. import _library_binding
from .._arguments import _thread_count
from .._callers import Closed, Uncopied
from .._handles import RUNNING, Handle, done
from .._library_calls import _NOTHING, lend, quick, whole
from .._live import as_view
from ._dense_network import _CANCELLED, NetworkError

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Buffer, Unpack

    from .._reward._environment import NativeEnvironment
    from .._types import LessonRule
    from ._dense_network import DenseNetwork

_KIND: Final = "owned_rollout"
_SHAPE: Final = 1


class Rule(Structure):
    """`ElisaLearnRolloutRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum",
                                                "second_decay", "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved"))]


class Aims(Structure):
    """`ElisaLearnRolloutAims`."""

    _fields_ = [*((name, c_float) for name in ("discount", "reach", "entropy", "guess", "limit")),
                *((name, c_uint32) for name in ("even", "continuing", "seed"))]


def answered(status: int, learner: int = 0) -> None:
    """Raise what a status of the library says, if it is not success."""
    if status == RUNNING:
        done(status, learner)
    if status:
        raise NetworkError(status, _library_binding.explained(status))


def made(how: str, *settings: object) -> Handle:
    """A learner of the library that its function of this name makes."""
    number = array("Q", (0,))
    answered(quick(f"{_KIND}_{how}")(*settings, *lend(number)))
    return Handle.adopted(_KIND, number[0])


def steps_of(learner: Handle) -> int:
    """How many steps the rollout has so far."""
    taken = array("Q", (0,))
    learner.does("steps", *lend(taken))
    return taken[0]


def _seen(values: Buffer) -> tuple[Any, Any]:
    """Lend float32 values for one call. Arrays, the common case, need no view of them first."""
    if type(values) is array and values.typecode == "f":
        return lend(values)
    view = as_view(values)
    if view.format != "f" or not view.c_contiguous:
        raise TypeError("expected a contiguous float32 buffer")
    return lend(view.cast("B").cast("f")) if view.nbytes else _NOTHING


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

    The library keeps the record, which grows with the rollout. Observations and rewards are contiguous float32 buffers.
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
        self._shown = Rule(*self._timing, threads=self._threads, epsilon=1e-8)
        aims = Aims(gamma, lambda_, entropy, value_weight, 0.0 if clip is None else clip, normalize, continuing, seed)
        # What every call copies to have room for its actions.
        self._idle = array("I", bytes(4 * network.batch))
        self._handle = made("open", *lend(network._counts), byref(aims), whole(seed))
        self._bind()

    def _bind(self) -> None:
        """Lend the network to every step from now on."""
        self._bound = self.network
        self._step = partial(quick(f"{_KIND}_step"), *self._whole(), byref(self._shown))

    def _whole(self) -> tuple[Any, ...]:
        """The learner and its network, as the library's functions for both take them."""
        return self._handle.number, *lend(self.network._counts), *lend(self.network._cells)

    @property
    def steps(self) -> int:
        """How many steps the rollout has so far."""
        return steps_of(self._handle)

    def start(self, observations: Buffer) -> array[int]:
        """Begin a rollout from rest with one frame, and return each environment's first action."""
        actions = self._idle[:]
        answered(quick(f"{_KIND}_start")(*self._whole(), byref(self._shown), *_seen(observations), *lend(actions)), self._handle.key)
        return actions

    def step(self, rewards: Buffer, observations: Buffer, ended: Iterable[bool] | None = None, *,
             elapsed: Buffer | None = None) -> array[int]:
        """Record what the actions led to, and return each environment's next action.

        `ended` marks the environments whose episodes ended with this reward, and `elapsed` gives how many
        discounted steps each reward took.
        """
        if self.network is not self._bound:
            self._bind()
        actions = self._idle[:]
        over = _NOTHING if ended is None else lend(array("I", map(bool, ended)))
        spans = _NOTHING if elapsed is None else _seen(elapsed)
        status = self._step(*_seen(rewards), *spans, *over, *_seen(observations), *lend(actions))
        if status:
            answered(status, self._handle.key)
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
        report = array("d", bytes(32))
        answered(quick(f"{_KIND}_learn")(*self._whole(), byref(rule), *_NOTHING, whole(passes), *lend(report)), self._handle.key)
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
        rule, completed, reports = self._rule(eta, **settings), array("Q", (0,)), array("d", bytes(32 * rollouts))
        learner = self._handle
        status = quick(f"{_KIND}_practise")(*self._whole(), byref(rule), *_NOTHING, c_void_p(environment.address), whole(steps),
                                            whole(passes), *lend(reports), *lend(completed), None)
        environment.raise_failure()
        if status != _CANCELLED:
            answered(status, learner.key)
        return tuple(RolloutReport(*reports[4 * turn:4 * turn + 4]) for turn in range(completed[0]))

    def save(self, path: str | os.PathLike[str]) -> None:
        """Replace the file at `path` in one step with a checkpoint of the rollout. Save the network beside it."""
        answered(quick(f"{_KIND}_save")(self._handle.number, c_char_p(os.fsencode(path))))

    def load(self, path: str | os.PathLike[str]) -> None:
        """Carry on from the rollout at `path`, with its aims, over a network that has carried on from its own checkpoint."""
        try:
            self._handle = made("load", c_char_p(os.fsencode(path)), *lend(self.network._counts))
        except NetworkError as error:
            if error.status == _SHAPE:
                raise ValueError("the checkpoint holds a rollout of a network of another shape") from None
            raise
        self._bind()
