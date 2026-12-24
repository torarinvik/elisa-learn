"""The call in which the library teaches a predictor's network on a GPU what actions lead to."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_uint32, c_uint64
from typing import TYPE_CHECKING, Final, NamedTuple

from .._arguments import _step_parameters
from .._descent import _MOMENTS
from .._gpu_training._block_calls import watched
from .._gpu_training._blocks import _check_learns_blocks, _passes, _settings
from .._library_binding import flag
from .._library_calls import fields, lend, quick, whole
from .._live import as_view
from ._successor_files import _Rule

if TYPE_CHECKING:
    from .._library_binding import Cancellation
    from .._types import Codes, EventSchema, Floats, MatrixPrecision
    from ._learning_rules import LearningRule
    from ._successor import SuccessorPredictor

_SHAPE, _NONFINITE, _CANCELLED, _DIVERGED, _NO_SUCH, _UNOBSERVED = 1, 2, 5, 12, 24, 25
_REFUSALS: Final = {_SHAPE: "state and sequence buffers must match the predictor dimensions",
                    _NONFINITE: "observed successor features must be finite",
                    _UNOBSERVED: "a training chunk must contain an observed successor"}


class _Plan(Structure):
    """`ElisaLearnSuccessorPlan`."""

    _fields_ = [*fields(c_uint64, "features", "actions", "block", "checkpoint", "passes"),
                *fields(c_uint32, "start", "reset", "forward", "reserved")]


class _Way(Structure):
    """`ElisaLearnReplayPlan`."""

    _fields_ = [("most", c_uint64), *fields(c_uint32, "passes", "products", "input_halves", "half_rates")]


class Followed(NamedTuple):
    """What the executed actions led to: features, or events with the schema that they have to keep to."""

    actions: Codes
    features: Floats
    events: Codes | None
    schema: EventSchema | None
    precision: array[float]


class Schedule(NamedTuple):
    """How the steps are cut into updates."""

    steps: int
    block: int
    passes: int
    start: bool
    reset: bool


def rule_there(predictor: SuccessorPredictor, eta: float, rule: LearningRule) -> _Rule:
    """The rule of a call, once the network keeps the moments that it needs."""
    timing = dict(zip(("dt", "tau_m", "tau_r", "eta"), _step_parameters(1, **predictor._timing, eta=eta)[1:]))
    predictor.network._start_moments(_MOMENTS[:rule.moments])
    return _Rule(**timing, momentum=rule.momentum, second_decay=rule.second_decay, epsilon=rule.epsilon, adam=rule.optimizer == "adam")


def way_there(block: int, dt: float, matrix_precision: MatrixPrecision, most: int = 0) -> _Way:
    """How the device takes its blocks."""
    device = _passes(_settings(block, "zero", 1.0, 0.0, None, 0.0, dt, matrix_precision))
    return _Way(most, device.passes, device.products, device.input_halves, device.half_rates)


def train_on_device(predictor: SuccessorPredictor, frames: Floats, followed: Followed, schedule: Schedule, eta: float,
                    rule: LearningRule, matrix_precision: MatrixPrecision) -> float:
    """Learn from the histories on the network's GPU, and return the mean squared error of the features."""
    gpu = _check_learns_blocks(predictor.network._gpu)
    way = way_there(schedule.block, predictor._timing["dt"], matrix_precision)
    own = rule_there(predictor, eta, rule)
    plan = _Plan(features=predictor._feature_width, actions=predictor._actions, block=schedule.block, passes=schedule.passes,
                 start=schedule.start, reset=schedule.reset)
    events, (offsets, allowed) = followed.events or array("I"), followed.schema or (array("Q"), array("I"))
    given = (*lend(as_view(frames)), *lend(followed.actions), *lend(followed.features), *lend(events), *lend(offsets), *lend(allowed),
             *lend(predictor._catalog), *lend(followed.precision))
    loss = array("d", (0.0,))

    def taken(cancelled: Cancellation | None) -> int:
        with gpu._lock:
            return quick("device_successor_learn")(whole(gpu._copy_number), byref(own), byref(plan), byref(way), *given, *lend(loss),
                                                   *lend(gpu._message), flag(cancelled))

    status = watched(gpu, schedule.steps * schedule.passes, schedule.passes == 1 and schedule.steps <= schedule.block, taken)
    gpu.settled_passes, gpu._holds_blocks = gpu._report().passes, gpu._holds_blocks or status == 0
    if status == _NO_SUCH:
        raise ValueError("actions contains an index outside the predictor" if followed.events is None else
                         "observed event is outside the action's event schema")
    if status in _REFUSALS:
        raise ValueError(_REFUSALS[status])
    # A loss that is no longer finite says so itself.
    if status not in (0, _DIVERGED, _CANCELLED):
        gpu.refused(status)
    return float("nan") if status == _DIVERGED else loss[0]
