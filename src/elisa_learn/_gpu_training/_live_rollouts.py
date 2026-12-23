"""Whole rollouts by a network on a GPU: acting and learning, each in one call of the C library."""

from __future__ import annotations

from ctypes import POINTER, Structure, byref, c_char_p, c_double, c_int32, c_size_t, c_uint32, c_uint64
from functools import lru_cache
from typing import TYPE_CHECKING, Any

from .._library_binding import functions, lent
from ..networks._dense_network import _CELLS, _COUNTS, _REALS, _frames, _reals
from ._live_signals import lent_out

if TYPE_CHECKING:
    from array import array
    from collections.abc import Mapping, Sequence

_CHOICES = (POINTER(c_uint32), c_size_t)


class _Rule(Structure):
    """`ElisaLearnRolloutRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "weight_decay", "momentum", "second_decay",
                                                "epsilon")),
                *((name, c_uint32) for name in ("nesterov", "adam", "threads", "reserved"))]


@lru_cache(maxsize=1)
def _calls() -> dict[str, Any]:
    network = (*_COUNTS, *_COUNTS, *_CHOICES, *_COUNTS, *_CHOICES, *_CELLS, POINTER(_Rule))
    return functions("rollout_", {
        "learn_live": (*network, c_uint64, *_REALS, c_char_p, c_size_t),
        "practise_live": (*network, c_size_t, c_uint64, c_uint64, *_REALS, *_COUNTS, c_char_p, c_size_t, _CHOICES[0]),
    }, c_int32)


def rollout_rule(timing: Mapping[str, float], eta: float, weight_decay: float, momentum: float, nesterov: bool,
                 adam: Mapping[str, Any]) -> Any:
    """How a network runs, and how a step moves its weights."""
    return _Rule(*(timing[name] for name in ("dt", "tau_m", "tau_r")), eta, weight_decay, momentum, adam["second_decay"],
                 adam["epsilon"], nesterov, adam["stepping"], 1, 0)


def _record(record: tuple[array[int], array[int], array[float]]) -> tuple[Any, ...]:
    counts, choices, cells = record
    return *lent(counts, c_uint64, "Q"), *lent(choices, c_uint32, "I"), *_frames(cells)


def learn(network: Any, record: tuple[Any, ...], rule: Any, passes: int, report: array[float]) -> int:
    """Teach the network from the rollout on record, and return the library's status."""
    return lent_out(network, lambda place, message: _calls()["learn_live"](
        *place, *_record(record), byref(rule), passes, *_reals(report), *message))


def practise(network: Any, record: tuple[Any, ...], rule: Any, environment: int, steps: int, passes: int,
             reports: Sequence[float], completed: array[int]) -> int:
    """Act and learn as many times as `reports` has room for, and return the library's status."""
    return lent_out(network, lambda place, message: _calls()["practise_live"](
        *place, *_record(record), byref(rule), environment, steps, passes, *_reals(reports),
        *lent(completed, c_uint64, "Q"), *message, None))
