"""The EVLE block objective for an independently observed subset of output rates."""

from .._arguments import _step_parameters
from .._descent import _descent, _wanted_moments
from ._blocks import _MASKED_TARGETS, _check_learns_blocks, _settings


def train_prediction(model, frames, targets, *, block, dt, tau_m, tau_r, eta, optimizer, matrix_precision, start):
    gpu = model._gpu
    _check_learns_blocks(gpu)
    if not gpu.supports_masked_targets:
        raise RuntimeError("rebuild the GPU backend and its kernels for predictive learning")
    batch = model._layers[0].batch
    steps = len(frames) // (batch * model._layers[0].inputs)
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
    settings = _settings(block, "zero", 1.0, 0.0, None, 0.0, integration[0], matrix_precision)

    def descent(number):
        return _descent(optimizer, 0.0, False, None, None, model._adam_steps + number)

    momentum, _, adam = descent(0)
    model._start_moments(_wanted_moments(momentum, adam))
    if start:
        model.reset_state()
    loss = model._block_learner.train(frames, targets, batch, steps, (*integration, 1.0), settings, descent,
                                     supervised=_MASKED_TARGETS)
    model._steps += steps
    if adam["stepping"]:
        model._adam_steps += -(-steps // block)
    return loss
