"""Curvature steps on networks kept on a GPU, with every block of a call taken in one call of the C library."""

from __future__ import annotations

from array import array
from ctypes import (
    POINTER,
    Structure,
    addressof,
    byref,
    c_char_p,
    c_int32,
    c_size_t,
    c_uint32,
    c_uint64,
    create_string_buffer,
)
from functools import lru_cache
from time import perf_counter
from typing import TYPE_CHECKING, Any, Final, NamedTuple, TypeVar

from .._descent import _QUIET_ADAM
from .._library_binding import Cancellation, explained, flag, functions, lent
from ..networks._block_learner import _CURVATURES, BlockPlan, PassPlan
from ..networks._dense_network import (
    _CANCELLED,
    _CELLS,
    _COUNTS,
    _DIVERGED,
    _REALS,
    Rule,
    _frames,
    _reals,
    described_counts,
)
from ..networks._native_fit import _interruptible
from ._curvature import DevicePreconditioner

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from typing_extensions import Buffer

    from .._types import CurvatureSettings
    from ._curvature import Preconditioner
    from ._gpu import BlockPlan as DevicePlan
    from ._gpu import GPUTraining

Made = TypeVar("Made")
_UNSOLVED: Final = 20
# The seconds that a call may keep Ctrl-C waiting.
_BRIEF: Final = 0.1
# What the library's count after those of `LearnerCounts` and the inverses' says of a learner whose device keeps its
# boundary, and either its curvature too or not.
_APART: Final = 2
_BESIDE: Final = 3
_COUNTER_RANGE: Final = 2**32


class _LiveTrainer(Structure):
    """`ElisaLearnLiveTrainer`."""

    _fields_ = [(name, c_uint64) for name in ("library", "trainer", "layout", "settings", "cells")]


class Lessons(NamedTuple):
    """Every network's inputs and targets, network by network, the batch, and each layer's outputs and inputs."""

    inputs: Buffer
    targets: Buffer
    batch: int
    shapes: Sequence[tuple[int, int]]


class LearnerCounts(NamedTuple):
    """How many blocks a learner has taken, how many gradients its factors, how many steps its trust region kept and
    how many it took back, and whether the next block follows the last in time, as the library orders them."""

    blocks: int
    folds: int
    accepted: int
    rejected: int
    continues: bool


@lru_cache(maxsize=1)
def _followers() -> dict[str, Any]:
    learner = (POINTER(_LiveTrainer), *_COUNTS, *_COUNTS, *_REALS, POINTER(c_uint32), c_size_t, POINTER(Rule),
               POINTER(BlockPlan))
    lessons = (*_CELLS, *_CELLS, *_REALS, POINTER(c_uint32), c_size_t, c_char_p, c_size_t, POINTER(c_uint32))
    return functions("", {"blocks_follow": (*learner, *lessons),
                          "sequences_follow": (*learner, *_REALS, *lessons)}, c_int32)


def follow(gpu: GPUTraining, lessons: Lessons, integration: Sequence[float], settings: DevicePlan,
           newton: CurvatureSettings, steps: Preconditioner, counts: LearnerCounts, cancelled: Cancellation | None,
           rates: array[float] | None = None) -> tuple[LearnerCounts, Callable[[], array[float] | None]]:
    """Take every block of the lessons, and move the curvatures' dampings and probes on.

    `integration` holds dt, tau_m, tau_r and eta, `settings` what the device is told of every block, and `newton`
    the call's own choices. Returns the learner's counts, and what gives each network's mean loss, None where
    the call was cancelled before its end, or raises why it ended early. With `rates`, the lessons are as many
    sequences, each a block from rest at a rate of its own, and there is a loss of every network for each.
    """
    (outputs, inputs), first = zip(*lessons.shapes), steps.curvatures[0]
    # The device knows the activations from its layout.
    described = described_counts(lessons.batch, [inputs[0], *outputs], [0] * len(outputs))
    rule = Rule(*integration[:4], newton["weight_decay"])
    plan = BlockPlan(length=settings.length, sequence=0 if rates is None else settings.length, calibrated=settings.boundary, forgetting=settings.forgetting,
                     whiten=settings.strength, whiten_cut=settings.cut, whiten_band=settings.band,
                     device=PassPlan(products=settings.products), curvature=_CURVATURES[newton["curvature"]],
                     probe_every=newton["probe_every"], probe_seed=newton["seed"] % _COUNTER_RANGE,
                     trust=bool(newton["trust"]), damping_floor=first.damping_floor, curvature_decay=first.decay,
                     step_bound=first.step_bound or 0.0, invert_every=first.invert_every, curvature_block=first.block)
    apart = isinstance(steps, DevicePreconditioner)
    kept = array("Q", (*counts, not steps.stale, _APART if apart else _BESIDE, first.block))
    # Each network's damping comes first among its values, and is the only one that the host keeps of a device's.
    values = array("d", bytes(8 * gpu.networks)) if apart else steps.values
    dampings: memoryview[float] = memoryview(values)[::len(values) // gpu.networks]  # type: ignore[assignment]  # FP64
    for network, curvature in enumerate(steps.curvatures):
        dampings[network] = curvature.damping
    losses = array("d", bytes(8 * gpu.networks * (1 if rates is None else len(rates))))
    settled, message = (c_uint32 * 1)(), create_string_buffer(1024)
    with gpu._lock:
        gpu._check_state()
        gpu._hold_blocks()
        gpu._set_descent(0.0, False, _QUIET_ADAM)
        gpu._set_time_rate(0.0)
        live = _LiveTrainer(gpu._library._handle, gpu._handle, addressof(gpu._layout), addressof(settings), gpu._count)
        take = _followers()["blocks_follow" if rates is None else "sequences_follow"]
        status = take(byref(live), *lent(described, c_uint64, "Q"), *lent(kept, c_uint64, "Q"), *_reals(values),
                      gpu._dynamic, len(gpu._dynamic), byref(rule), byref(plan), *(() if rates is None else _reals(rates)),
                      *_frames(lessons.inputs), *_frames(lessons.targets), *_reals(losses), settled, 1, message,
                      len(message), flag(cancelled))
        gpu.settled_passes = settled[0]
        # Where no inverse was found, the block left the weights as they were, and the trainer may go on.
        gpu._failed = bool(message.value) or status not in (0, _CANCELLED, _DIVERGED, _UNSOLVED)
    for curvature, damping in zip(steps.curvatures, dampings):
        curvature._damped(damping)
    steps.drawn(kept[1] - counts.folds, bool(kept[5]))

    def ended() -> array[float] | None:
        if gpu._failed:
            raise RuntimeError(message.value.decode(errors="replace") or explained(status))
        if status == _UNSOLVED:
            raise ArithmeticError("Cannot invert the damped curvature of a network")
        return None if status == _CANCELLED else losses

    return LearnerCounts(kept[0], kept[1], kept[2], kept[3], bool(kept[4])), ended


def watched(gpu: GPUTraining, steps: int, whole: bool, taken: Callable[[Cancellation | None], Made]) -> Made:
    """What `taken` returns, which trains for `steps` steps, all in one piece where `whole`.

    Ctrl-C ends a long call between its pieces. Python acts on it soon enough after a brief one.
    """
    started, brief = perf_counter(), whole or steps * gpu.step_seconds < _BRIEF
    losses = taken(None) if brief else _interruptible(taken, None)
    gpu.step_seconds = (perf_counter() - started) / steps
    return losses
