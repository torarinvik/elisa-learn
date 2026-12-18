"""Masked and composed prediction objectives for GPU block training."""

from array import array

from .._arguments import _step_parameters
from .._descent import _descent, _wanted_moments
from ._blocks import _MASKED_TARGETS, _check_learns_blocks, _settings


def prediction_mode(model, features, composed):
    if not composed:
        return _MASKED_TARGETS
    if not hasattr(model._gpu._library, "elisa_gpu_supports_composed_targets"):
        raise RuntimeError("rebuild the GPU backend and its kernels for compositional prediction")
    if model._layers[-1].activation != "linear":
        raise ValueError("GPU compositional prediction requires a linear output layer")
    return _MASKED_TARGETS + features


def _interleave(targets, coefficients, features):
    rows = len(targets) // features
    groups = len(coefficients) // rows
    stride = features + groups
    packed = array("f", [0.0]) * (rows * stride)
    output, targets, coefficients = map(memoryview, (packed, targets, coefficients))
    for row in range(rows):
        start = row * stride
        output[start:start + features] = targets[row * features:(row + 1) * features]
        output[start + features:start + stride] = coefficients[row * groups:(row + 1) * groups]
    return packed, stride


def train_prediction(model, frames, targets, *, block, dt, tau_m, tau_r, eta, optimizer, matrix_precision, start,
                     mix=None, features=None):
    gpu = model._gpu
    _check_learns_blocks(gpu)
    if not gpu.supports_masked_targets:
        raise RuntimeError("rebuild the GPU backend and its kernels for predictive learning")
    batch = model._layers[0].batch
    steps = len(frames) // (batch * model._layers[0].inputs)
    supervision = prediction_mode(model, features, mix is not None)
    factor = 1.0
    if mix is not None:
        targets, stride = _interleave(targets, mix, features)
        factor = stride / features
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
    settings = _settings(block, "zero", 1.0, 0.0, None, 0.0, integration[0], matrix_precision)

    def descent(number):
        return _descent(optimizer, 0.0, False, None, None, model._adam_steps + number)

    momentum, _, adam = descent(0)
    model._start_moments(_wanted_moments(momentum, adam))
    if start:
        model.reset_state()
    loss = model._block_learner.train(frames, targets, batch, steps, (*integration, 1.0), settings, descent,
                                     supervised=supervision)
    model._steps += steps
    if adam["stepping"]:
        model._adam_steps += -(-steps // block)
    return loss * factor
