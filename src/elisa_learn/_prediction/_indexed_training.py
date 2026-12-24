"""Hand packed successor inputs to the library, which trains a predictor on them."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from typing import TYPE_CHECKING

from .._arguments import _step_parameters
from .._layers import _cpu_backend
from .._library_calls import count, fields, lend, quick
from .._owned import MOMENTS, at_home

if TYPE_CHECKING:
    from .._types import Actions, Codes, EventSchema, Floats
    from ._learning_rules import LearningRule
    from ._successor import SuccessorPredictor

# Bound both row objects and optional integers in the binding's temporary arena.
_ACTION_ROWS = 512
_ACTION_VALUES = 32768

_ONE = count(1)
_NONFINITE, _SETTING, _NO_ACTION, _EMPTY = 2, 11, 24, 25
_OUTSIDE = "actions contains an index outside the predictor"
_FAILURE = {
    _NONFINITE: "observed successor features must be finite",
    _NO_ACTION: _OUTSIDE,
    _EMPTY: "a training chunk must contain an observed successor",
}


class Plan(Structure):
    """`ElisaLearnSuccessorPlan`."""

    _fields_ = (*fields(c_uint64, "features", "actions", "block", "checkpoint", "passes"),
                *fields(c_uint32, "start", "reset", "forward", "reserved"))


def _encode_rows(rows: Actions, batch: int, choices: int, output: memoryview[int], shape_error: str, *,
                 streaming: bool = False) -> None:
    backend = _cpu_backend()
    try:
        if streaming:
            if not backend.stream_actions(rows, None, list, tuple, batch, choices, output):
                raise ValueError(shape_error)
        else:
            backend.encode_actions(rows, batch, choices, output)  # type: ignore[arg-type]  # a tuple of rows, for no stream
    except backend.ReplayTargetError as error:
        raise ValueError(shape_error if error.variant == "Shape" else _OUTSIDE) from error
    except OverflowError as error:
        raise ValueError(_OUTSIDE) from error


def _executed_actions(actions: Actions, steps: int, batch: int, choices: int, *, encoded_actions: bool = False,
                      shape_error: str = "actions must have one batch of action indices per step") -> memoryview[int]:
    if encoded_actions:
        codes = memoryview(actions)  # type: ignore[arg-type]  # as the caller says that they are encoded
        if codes.format != "I" or codes.itemsize != 4:
            raise TypeError("encoded actions must use native unsigned 32-bit integers")
        if codes.shape != (steps, batch) or not codes.c_contiguous:
            raise ValueError(f"encoded actions must be contiguous with shape ({steps}, {batch})")
        return codes.cast("B").cast("I")
    source = tuple(actions) if type(actions) is list or type(actions) is tuple else None
    if batch <= 0 or steps < 0 or (source is not None and len(source) != steps):
        raise ValueError(shape_error)
    executed = memoryview(bytearray(4 * steps * batch)).cast("I")
    if source is not None and _cpu_backend().concrete_rows(source, list, tuple):
        # Hold the outer sequence stable across blocks. New bindings snapshot
        # mutable rows before any __index__ callback and borrow exact integers.
        stable_rows = getattr(_cpu_backend(), "__elisa_stable_i64_rows__", 0)
        block = min(_ACTION_ROWS, max(1, _ACTION_VALUES // batch))
        for start in range(0, steps, block):
            stop = start + block
            rows = source[start:stop]
            if not stable_rows:
                rows = tuple(map(tuple, rows))
            _encode_rows(rows, batch, choices, executed[start * batch:stop * batch], shape_error)
        return executed

    del source
    _encode_rows(actions, batch, choices, executed, shape_error, streaming=True)
    return executed


def train_indexed(predictor: SuccessorPredictor, frames: Floats, actions: Actions, features: Floats,
                  events: Codes | None, *, block: int, eta: float, rule: LearningRule, start: bool,
                  checkpoint_steps: int | None, forward: bool, reset_each_block: bool, passes: int,
                  precision: array[float], encoded_actions: bool, event_schema: EventSchema | None = None) -> float:
    model = predictor.network
    first = model._layers[0]
    choices = predictor._actions
    executed = (actions if events is not None else
                _executed_actions(actions, len(frames) // (first.batch * first.inputs), first.batch, choices,
                                  encoded_actions=encoded_actions))
    # One predictor keeps its timing, so the settings are converted again only when they change.
    stepped = predictor.__dict__.get("_stepped")
    if stepped is None or stepped[0] != (eta, rule):
        stepped = predictor._stepped = (eta, rule), rule.by(*_step_parameters(1, **predictor._timing, eta=eta)[1:])
    settings = stepped[1]
    plan = Plan(predictor._feature_width, choices, block, checkpoint_steps or 0, passes, bool(start), bool(reset_each_block),
                forward)
    offsets, allowed = event_schema or (array("Q"), array("I"))
    given = (byref(settings), byref(plan), *lend(frames), *lend(executed), *lend(features),
             *lend(array("I") if events is None else events), *lend(offsets), *lend(allowed), *lend(predictor._catalog),
             *lend(precision))
    own, loss, status = at_home(model), c_double(), 0
    if own.counts[MOMENTS] < rule.moments:
        # A call that is refused leaves the network without them.
        status = quick("successor_check")(*own.lent(), *given)
        if not status:
            own.remember(rule.moments)
    status = status or quick("successor_learn")(*own.lent(), *given, byref(loss), _ONE)
    if status == _SETTING:
        model._refused(settings.dt)
    if status:
        raise ValueError("action and event indices must match the predictor's event schema"
                         if status == _NO_ACTION and events is not None else
                         _FAILURE.get(status, "state and sequence buffers must match the predictor dimensions"))
    model._block_learner.continues = False
    return loss.value
