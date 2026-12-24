"""What the library's functions take that teach a network by any signals at its outputs."""

from __future__ import annotations

from ctypes import Structure, c_double, c_float, c_uint32, c_uint64
from operator import index
from typing import TYPE_CHECKING, Any

from .._arguments import _finite_fp32, _weight_keep
from .._descent import _wanted_moments
from .._library_binding import explained
from .._library_calls import fields, quick
from .._listener import Listener
from .._owned import at_home

if TYPE_CHECKING:
    from .._network import MultilayerGLE
    from .._owned import OwnedNetwork
    from .._types import DescentRule, Goal

SETTING = 11
_CANCELLED = 5
_SEEDS = 2**64


class Rule(Structure):
    """`ElisaLearnCreditRule`."""

    _fields_ = [*fields(c_double, "eta", "weight_decay", "momentum", "second_decay", "epsilon"), *fields(c_uint32, "nesterov", "adam")]


class Block(Structure):
    """`ElisaLearnCreditBlock`."""

    _fields_ = [*fields(c_double, "dt", "tau_m", "tau_r"), *fields(c_uint64, "steps", "rows"), *fields(c_uint32, "fresh", "threads")]


class Practice(Structure):
    """`ElisaLearnPractice`."""

    _fields_ = [*fields(c_uint64, "rows", "count", "seed", "patience"), ("margin", c_double), ("aim", c_uint32),
                *fields(c_float, "weight", "floor", "even"), *fields(c_uint32, "parts", "any_right", "shuffled", "threads")]


def practice_of(goal: Goal, patience: int, margin: float, **rows: int) -> Practice:
    """How a fit judges its outputs and when it ends, and what one of `rows` says besides."""
    return Practice(patience=patience, margin=margin, aim=goal["aim"], weight=goal["weight"], floor=goal["floor"],
                    even=goal["even"], parts=goal["parts"], any_right=goal["any_right"], **rows)


def seed_of(seed: int) -> int:
    seed = index(seed)
    if not 0 <= seed < _SEEDS:
        raise ValueError("seed must be a whole number of 64 bits")
    return seed


def descending(network: MultilayerGLE, eta: float, rule: DescentRule, weight_decay: float) -> tuple[Rule, OwnedNetwork]:
    """How a step at this rate moves the weights, and the network with room for the moments that this needs."""
    eta, (momentum, nesterov, adam) = _finite_fp32(eta, "eta"), rule
    _weight_keep(eta, weight_decay)
    return (Rule(eta, weight_decay, momentum, adam["second_decay"], adam["epsilon"], nesterov, adam["stepping"]),
            at_home(network, len(_wanted_moments(momentum, adam))))


def checked(status: int, network: MultilayerGLE, dt: float, wrong: str) -> None:
    """Raise what a call on the network was refused for: a layer's own settings, or else what `wrong` says."""
    if status == SETTING:
        network._refused(dt)
    if status:
        raise ValueError(wrong)


def fitted(name: str, network: MultilayerGLE, dt: float, wrong: str, *arguments: Any) -> None:  # noqa: ANN401 - what `quick` takes
    """Let the library fit a network, until Ctrl-C or the end. What was learned by then stays."""
    listener = Listener()
    try:
        status = quick(name)(*arguments, listener.lent())
    finally:
        network._block_learner.continues = False
    listener.raise_failure()
    if status == _CANCELLED:
        raise RuntimeError(explained(status))
    checked(status, network, dt, wrong)
