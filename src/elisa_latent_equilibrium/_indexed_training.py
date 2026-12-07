"""Bind packed successor inputs to the CPU's native training loop."""

import sys
from array import array
from operator import index

from ._arguments import _step_parameters
from ._descent import _descent, _wanted_moments

_FAILURE = {
    -1.0: "state and sequence buffers must match the predictor dimensions",
    -2.0: "actions contains an index outside the predictor",
    -3.0: "observed successor features must be finite",
    -4.0: "a training chunk must contain an observed successor",
    -5.0: "action and event indices must match the predictor's event schema",
}


# The package imports this module before it defines the CPU backend, so training looks the backend up when it runs.
_package = sys.modules[__package__]


def _executed_actions(actions, steps, batch, choices):
    frames = iter(actions)

    def indices():
        for _ in range(steps):
            frame = next(frames, ())
            row = tuple(frame) if frame is not None else ()
            if len(row) != batch:
                raise ValueError("actions must have one batch of action indices per step")
            for action in row:
                if action is None:
                    yield 0
                else:
                    selected = index(action)
                    if not 0 <= selected < choices:
                        raise ValueError(_FAILURE[-2.0])
                    yield selected + 1
        for _ in frames:
            raise ValueError("actions must have one batch of action indices per step")

    return array("I", indices())


def train_indexed(predictor, frames, actions, features, events, *, block, eta, optimizer,
                  start, checkpoint_steps, forward, reset_each_block, passes):
    backend = _package._cpu_backend()
    entry = getattr(backend, "train_indexed_prediction", None)
    if entry is None:
        raise RuntimeError("rebuild the CPU extension for indexed prediction training")
    model = predictor.network
    first = model._layers[0]
    steps = len(frames) // (first.batch * first.inputs)
    choices = predictor._actions
    executed = _executed_actions(actions, steps, first.batch, choices) if events is None else actions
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
                   features=features, catalog=predictor._catalog)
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
