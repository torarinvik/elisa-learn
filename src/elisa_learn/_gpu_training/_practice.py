"""The calls in which the library practises on a network's copy on a GPU: for an aim of its outputs, and by rollouts."""

from __future__ import annotations

from array import array
from ctypes import byref, c_void_p
from typing import TYPE_CHECKING, Any, NamedTuple

from .._credit._calls import Block, Rule, practice_of
from .._library_binding import flag
from .._library_calls import lend, quick, whole
from .._live import as_view
from ..networks._rollout_learner import Rule as RolloutRule
from ._block_calls import watched

if TYPE_CHECKING:
    from .._library_binding import Cancellation
    from .._network import MultilayerGLE
    from .._types import AdamRule, Dynamics, Floats, Goal
    from ._gpu import GPUTraining

    Record = tuple[array[int], array[int], array[float]]

# The device failed, there is no memory, or another call on the network has not come back. A caller has words for the rest.
_FAILURES = {21, 52, 56}


class Practice(NamedTuple):
    """How a practice goes: how many steps each block has, an objective's goal, how long steps last, how they move the
    weights, and when to stop early, with a patience of 0 for never."""

    block: int
    goal: Goal
    timing: Dynamics
    eta: float
    weight_decay: float
    momentum: float
    nesterov: bool
    adam: AdamRule
    patience: int
    margin: float


def _copy_of(network: MultilayerGLE) -> GPUTraining:
    gpu = network._gpu
    assert gpu is not None  # a network on the CPU learns by the library's calls for the CPU
    return gpu


def _answered(gpu: GPUTraining, status: int) -> int:
    """The status of a call, or the error that the device or another call on the network raised."""
    if status in _FAILURES:
        gpu.refused(status)
    return status


def practise(network: MultilayerGLE, practice: Practice, inputs: Floats, targets: Floats,
             epochs: int) -> array[float] | None:
    """Learn from many blocks, each from rest, and return the mean loss of each epoch there was.

    None says that something does not fit or that a loss is not a number.
    """
    gpu, first, goal, adam = _copy_of(network), network._layers[0], practice.goal, practice.adam
    rule = Rule(practice.eta, practice.weight_decay, practice.momentum, adam["second_decay"], adam["epsilon"],
                practice.nesterov, adam["stepping"])
    timing = practice.timing
    block = Block(timing["dt"], timing["tau_m"], timing["tau_r"], practice.block, 0, 1, 1)
    losses, completed = array("d", bytes(8 * epochs)), array("Q", (0,))

    def taken(cancelled: Cancellation | None) -> int:
        with gpu._lock:
            return quick("device_network_practise")(
                whole(gpu._copy_number), byref(rule), byref(block), byref(practice_of(goal, practice.patience, practice.margin)),
                *lend(goal["precision"]), *lend(as_view(inputs)), *lend(as_view(targets)), *lend(losses), *lend(completed),
                *lend(gpu._message), flag(cancelled))

    status = watched(gpu, epochs * max(len(inputs) // (first.batch * first.inputs), 1), False, taken)
    return None if _answered(gpu, status) else losses[:completed[0]]


def rollout_rule(timing: Dynamics, eta: float, weight_decay: float, momentum: float, nesterov: bool,
                 adam: AdamRule) -> RolloutRule:
    """How a network runs, and how a step moves its weights."""
    return RolloutRule(timing["dt"], timing["tau_m"], timing["tau_r"], eta, weight_decay, momentum, adam["second_decay"],
                       adam["epsilon"], nesterov, adam["stepping"], 1, 0)


def _lent(record: Record) -> tuple[Any, ...]:
    counts, choices, cells = record
    return *lend(counts), *lend(choices), *lend(cells)


def learn_rollout(network: MultilayerGLE, record: Record, rule: RolloutRule, passes: int, report: array[float]) -> int:
    """Teach the network from the rollout on record, and return the library's status."""
    gpu = _copy_of(network)
    with gpu._lock:
        status = quick("device_network_rollout_learn")(
            whole(gpu._copy_number), *_lent(record), byref(rule), whole(passes), *lend(report), *lend(gpu._message))
    return _answered(gpu, status)


def practise_rollouts(network: MultilayerGLE, record: Record, rule: RolloutRule, environment: int, steps: int, passes: int,
                      reports: array[float], completed: array[int]) -> int:
    """Act and learn as many times as `reports` has room for, and return the library's status."""
    gpu = _copy_of(network)
    with gpu._lock:
        status = quick("device_network_rollout_practise")(
            whole(gpu._copy_number), *_lent(record), byref(rule), c_void_p(environment), whole(steps), whole(passes), *lend(reports),
            *lend(completed), *lend(gpu._message), None)
    return _answered(gpu, status)
