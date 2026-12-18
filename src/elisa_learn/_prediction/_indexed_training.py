"""Bind packed successor inputs to the CPU's native training loop."""

from array import array
from operator import index

from .._arguments import _step_parameters
from .._descent import _descent, _wanted_moments
from .._layers import _cpu_backend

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


def _has_action(frame):
    for item in frame:
        if item is not None:
            return True
    return False


def _encode_rows(rows, batch, choices, output, shape_error):
    backend = _cpu_backend()
    try:
        backend.encode_actions(rows, batch, choices, output)
    except backend.ReplayTargetError as error:
        raise ValueError(shape_error if error.variant == "Shape" else _FAILURE[-2.0]) from error
    except OverflowError as error:
        raise ValueError(_FAILURE[-2.0]) from error


def _executed_actions(actions, steps, batch, choices, *, encoded_actions=False,
                      shape_error="actions must have one batch of action indices per step"):
    if encoded_actions:
        codes = memoryview(actions)
        if codes.format != "I" or codes.itemsize != 4:
            raise TypeError("encoded actions must use native unsigned 32-bit integers")
        if codes.shape != (steps, batch) or not codes.c_contiguous:
            raise ValueError(f"encoded actions must be contiguous with shape ({steps}, {batch})")
        return codes.cast("B").cast("I")
    executed = array("I", [0]) * (steps * batch)
    source = tuple(actions) if type(actions) is list or type(actions) is tuple else None
    if source is not None and _cpu_backend().concrete_rows(source, list, tuple):
        if batch <= 0 or len(actions) != steps:
            raise ValueError(shape_error)
        # Hold the outer sequence stable across blocks. New bindings snapshot
        # mutable rows before any __index__ callback and borrow exact integers.
        stable_rows = getattr(_cpu_backend(), "__elisa_stable_i64_rows__", 0)
        block = min(_ACTION_ROWS, max(1, _ACTION_VALUES // batch))
        output = memoryview(executed)
        for start in range(0, steps, block):
            stop = start + block
            rows = source[start:stop]
            if not stable_rows:
                rows = tuple(map(tuple, rows))
            _encode_rows(rows, batch, choices, output[start * batch:stop * batch], shape_error)
        return executed

    del source
    # Iterators may reuse a single row or have no end. Consume each row once.
    # At 32 columns even sparse rows amortize a binding call. Snapshot only
    # the current row because the producer can mutate it on the next step.
    output = memoryview(executed) if batch >= 32 else None
    frames = iter(actions)
    position = 0
    for _ in range(steps):
        frame = next(frames, None)
        if frame is None:
            raise ValueError(shape_error)
        stop = position + batch
        if output is not None and (type(frame) is list or type(frame) is tuple):
            if len(frame) != batch:
                raise ValueError(shape_error)
            # A missing row already has its final zero codes. Identity checks
            # avoid invoking equality or truth tests on custom action indices.
            if frame[0] is not None or _has_action(frame):
                _encode_rows((tuple(frame),), batch, choices, output[position:stop], shape_error)
            position = stop
            del frame
            continue
        for action in frame:
            if position == stop:
                raise ValueError(shape_error)
            if action is not None:
                selected = index(action)
                if not 0 <= selected < choices:
                    raise ValueError(_FAILURE[-2.0])
                executed[position] = selected + 1
            position += 1
        if position != stop:
            raise ValueError(shape_error)
        del frame
    for _ in frames:
        raise ValueError(shape_error)
    return executed


def train_indexed(predictor, frames, actions, features, events, *, block, eta, optimizer,
                  start, checkpoint_steps, forward, reset_each_block, passes, precision, encoded_actions):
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
    momentum, _, adam = _descent(optimizer, 0.0, False, None, None, model._adam_steps)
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
    targets = dict(actions=executed, events=array("I") if events is None else events,
                   features=features, catalog=predictor._catalog, precision=precision)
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
