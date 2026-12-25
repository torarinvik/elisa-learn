"""The library's learners of codes and of habits, which stay ready between two lessons."""

from __future__ import annotations

from ctypes import CFUNCTYPE, Structure, byref, c_double, c_uint32, c_uint64, c_void_p
from typing import TYPE_CHECKING, Any

from .._callers import Closed
from .._credit._buffers import zeros
from .._credit._calls import descending
from .._handles import Handle
from .._library_calls import fields, lend, whole
from .._owned import at_home
from ..objectives import MixtureLikelihood

if TYPE_CHECKING:
    from collections.abc import Callable

    from .._credit import SignalTrainer
    from .._owned import OwnedNetwork
    from .._types import Floats, Lent
    from ..objectives._outcomes import ChoiceLikelihood
    from ._buffers import Actions

# What the library answers where a setting is outside its range.
SETTING = 40


class _Pace(Structure):
    """`ElisaLearnCodePace`."""

    _fields_ = [*fields(c_double, "dt", "tau_m", "tau_r", "weight_decay", "momentum", "second_decay", "epsilon"),
                *fields(c_uint32, "nesterov", "adam", "threads", "reserved")]


class _Form(Structure):
    """`ElisaLearnActionForm`."""

    _fields_ = [*fields(c_uint64, "width", "guesses"), ("floor", c_double)]


JUDGE = CFUNCTYPE(c_double, c_void_p, c_void_p, c_void_p, c_uint64)


class Judge(Structure):
    """`ElisaLearnCodeJudge`."""

    _fields_ = [("context", c_void_p), ("judge", JUDGE)]


def form_of(actions: Actions, error: ChoiceLikelihood | MixtureLikelihood) -> _Form:
    guessing = isinstance(error, MixtureLikelihood)
    return _Form(actions.width, error.parts if guessing else 0, error.floor if guessing else 1.0)


def prepared(trainer: SignalTrainer, eta: float) -> tuple[_Pace, OwnedNetwork]:
    """How a trainer's network runs and learns, and the network with room for the moments that this needs."""
    rule, own = descending(trainer.network, eta, trainer._rule, trainer._weight_decay)
    return _Pace(**trainer._timing, weight_decay=rule.weight_decay, momentum=rule.momentum, second_decay=rule.second_decay,
                 epsilon=rule.epsilon, nesterov=rule.nesterov, adam=rule.adam, threads=trainer._threads), own


def answering(trainer: SignalTrainer) -> tuple[_Pace, OwnedNetwork]:
    """The same for a network that only answers, and so needs no moments."""
    return _Pace(**trainer._timing, threads=trainer._threads), at_home(trainer.network)


def decays_of(trainer: SignalTrainer) -> Floats:
    """What the trainer's traces keep, or nothing where its credit is exact."""
    return trainer._trace_decays if trainer._credit == "traces" else zeros(0)


class Learner(Closed):
    """One of the library's learners for the settings that it was last asked with. A copy begins with none.

    Between two lessons it holds nothing but room to work in, so nothing is lost where other settings need another.
    """

    def __init__(self, kind: str) -> None:
        self._kind = kind
        self._settings = b""
        self._handle: Handle | None = None

    def __reduce__(self) -> tuple[Callable[[str], Learner], tuple[str]]:
        return Learner, (self._kind,)

    def held(self, settings: tuple[Structure | int | float, ...], networks: tuple[OwnedNetwork | None, ...], decays: Lent) -> Handle:
        """The learner with these settings for networks of these shapes."""
        shapes = [b"" if network is None else bytes(network.counts[4:]) + bytes(network.counts[:2]) for network in networks]
        wanted = b"|".join([bytes(value) if isinstance(value, Structure) else repr(value).encode() for value in settings]
                           + shapes + [bytes(decays)])
        if self._handle is None or wanted != self._settings:
            given = [byref(value) if isinstance(value, Structure) else c_double(value) if isinstance(value, float) else whole(value)
                     for value in settings]
            self._handle = Handle(self._kind, *given, *(part for network in networks for part in lent(network)), *lend(decays))
            self._settings = wanted
        return self._handle


def lent(network: OwnedNetwork | None) -> tuple[Any, ...]:
    """A network as the library takes it, or one that is missing."""
    return (*lend(zeros(0)), *lend(zeros(0))) if network is None else network.lent()
