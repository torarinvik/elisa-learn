"""Whole rollouts by a network on a GPU: acting and learning, each in one call of the C library."""

from __future__ import annotations

from ctypes import POINTER, byref, c_char_p, c_int32, c_size_t, c_uint32, c_uint64, c_void_p
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Final

from .._library_binding import functions, lent
from ..networks._dense_network import _COUNTS, _REALS, _frames, _reals
from ..networks._rollout_learner import _CHOICES, _RECORD, Rule
from ._live_signals import lent_out

if TYPE_CHECKING:
    from array import array
    from collections.abc import Callable

    from typing_extensions import Buffer

    from .._network import MultilayerGLE
    from .._types import AdamRule, Dynamics

# The parameters of each function, as elisa_learn_policies.h declares them. The network's place comes first.
_NETWORK: Final = (*_COUNTS, *_COUNTS, *_CHOICES, *_RECORD, POINTER(Rule))
SIGNATURES: Final = {
    "learn_live": (*_NETWORK, c_uint64, *_REALS, c_char_p, c_size_t),
    "practise_live": (*_NETWORK, c_void_p, c_uint64, c_uint64, *_REALS, *_COUNTS, c_char_p, c_size_t, POINTER(c_uint32)),
}


@lru_cache(maxsize=1)
def _calls() -> dict[str, Callable[..., int]]:
    return functions("rollout_", SIGNATURES, c_int32)


def rollout_rule(timing: Dynamics, eta: float, weight_decay: float, momentum: float, nesterov: bool,
                 adam: AdamRule) -> Rule:
    """How a network runs, and how a step moves its weights."""
    return Rule(*(timing[name] for name in ("dt", "tau_m", "tau_r")), eta, weight_decay, momentum, adam["second_decay"],
                 adam["epsilon"], nesterov, adam["stepping"], 1, 0)


def _record(record: tuple[array[int], array[int], array[float]]) -> tuple[Any, ...]:
    counts, choices, cells = record
    return *lent(counts, c_uint64, "Q"), *lent(choices, c_uint32, "I"), *_frames(cells)


def learn(network: MultilayerGLE, record: tuple[Any, ...], rule: Rule, passes: int, report: array[float]) -> int:
    """Teach the network from the rollout on record, and return the library's status."""
    return lent_out(network, lambda place, message: _calls()["learn_live"](
        *place, *_record(record), byref(rule), passes, *_reals(report), *message))


def practise(network: MultilayerGLE, record: tuple[Any, ...], rule: Rule, environment: int, steps: int, passes: int,
             reports: Buffer, completed: array[int]) -> int:
    """Act and learn as many times as `reports` has room for, and return the library's status."""
    return lent_out(network, lambda place, message: _calls()["practise_live"](
        *place, *_record(record), byref(rule), environment, steps, passes, *_reals(reports),
        *lent(completed, c_uint64, "Q"), *message, None))
