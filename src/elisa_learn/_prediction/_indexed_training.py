"""Bind packed successor inputs to the CPU's native training loop."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._arguments import _step_parameters
from .._descent import _wanted_moments
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from .._types import Actions, Codes, EventSchema, Floats
    from ._learning_rules import LearningRule
    from ._successor import SuccessorPredictor

# Bound both row objects and optional integers in the binding's temporary arena.
_ACTION_ROWS = 512
_ACTION_VALUES = 32768

_FAILURE = {
    -1.0: "state and sequence buffers must match the predictor dimensions",
    -2.0: "actions contains an index outside the predictor",
    -3.0: "observed successor features must be finite",
    -4.0: "a training chunk must contain an observed successor",
    -5.0: "action and event indices must match the predictor's event schema",
}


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
        raise ValueError(shape_error if error.variant == "Shape" else _FAILURE[-2.0]) from error
    except OverflowError as error:
        raise ValueError(_FAILURE[-2.0]) from error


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
    backend = _cpu_backend()
    entry = getattr(backend, "train_indexed_prediction", None)
    if entry is None:
        raise RuntimeError("rebuild the CPU extension for indexed prediction training")
    model = predictor.network
    first = model._layers[0]
    steps = len(frames) // (first.batch * first.inputs)
    choices = predictor._actions
    executed = (actions if events is not None else
                _executed_actions(actions, steps, first.batch, choices, encoded_actions=encoded_actions))
    # One predictor keeps its timing, so the FP32 step is converted again only when eta changes.
    stepped = predictor.__dict__.get("_stepped")
    if stepped is None or stepped[0] != eta:
        stepped = predictor._stepped = eta, _step_parameters(1, **predictor._timing, eta=eta)[1:]
    dt, tau_m, tau_r, eta = stepped[1]
    momentum, _, adam = rule.descent(model._adam_steps)
    # Python checks types and nonaliasing when the model's buffers change. The
    # native call checks shapes and histories before applying updates.
    layers, models = model._cpu_bindings(dt)
    pending = []
    for layer, record in zip(model._layers, layers):
        for name in _wanted_moments(momentum, adam):
            if not record[name]:
                part = array("f", [0.0]) * (len(layer.weights) + len(layer.bias))
                record[name] = part
                pending.append((layer, name, part))
    shape = dict(batch=first.batch, block=block, checkpoint=checkpoint_steps or 0,
                 features=predictor._feature_width, actions=choices, start=bool(start),
                 reset_each_block=bool(reset_each_block), forward=forward, passes=passes)
    offsets, allowed = ((), ()) if event_schema is None else event_schema
    targets = dict(actions=executed, events=array("I") if events is None else events,
                   features=features, catalog=predictor._catalog, precision=precision,
                   event_offsets=offsets, allowed_events=allowed)
    loss = entry(layers, models, frames, targets, shape, dt, tau_m, tau_r, eta, momentum, adam)
    if loss < 0:
        raise ValueError(_FAILURE.get(loss, _FAILURE[-1.0]))
    for layer, name, part in pending:
        setattr(layer, name, part)
    model._steps += steps * passes
    if adam["stepping"]:
        model._adam_steps += (1 + (steps - 1) // block) * passes
    model._block_learner.continues = False
    return loss
