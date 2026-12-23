"""Masked and composed prediction objectives for GPU block training."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._arguments import _step_parameters
from .._descent import _descent, _wanted_moments
from ._blocks import _MASKED_TARGETS, _check_learns_blocks, _settings

if TYPE_CHECKING:
    from .._network import MultilayerGLE
    from .._types import DescentRule, Floats, MatrixPrecision, Optimizer


def prediction_mode(model: MultilayerGLE, features: int, composed: bool) -> int:
    if not composed:
        return _MASKED_TARGETS
    if not hasattr(_check_learns_blocks(model._gpu)._library, "elisa_gpu_supports_composed_targets"):
        raise RuntimeError("rebuild the GPU backend and its kernels for compositional prediction")
    if model._layers[-1].activation != "linear":
        raise ValueError("GPU compositional prediction requires a linear output layer")
    return _MASKED_TARGETS + features


def train_prediction(model: MultilayerGLE, frames: Floats, targets: Floats, *, block: int, dt: float, tau_m: float,
                     tau_r: float, eta: float, optimizer: Optimizer, matrix_precision: MatrixPrecision, start: bool,
                     features: int, composed: bool = False) -> float:
    if not _check_learns_blocks(model._gpu).supports_masked_targets:
        raise RuntimeError("rebuild the GPU backend and its kernels for predictive learning")
    batch = model._layers[0].batch
    steps = len(frames) // (batch * model._layers[0].inputs)
    supervision = prediction_mode(model, features, composed)
    factor = 1.0
    if composed:
        stride = len(targets) // (batch * steps)
        factor = stride / features
    _, *integration = _step_parameters(1, dt, tau_m, tau_r, eta)
    settings = _settings(block, "zero", 1.0, 0.0, None, 0.0, integration[0], matrix_precision)

    def descent(number: int) -> DescentRule:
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
    return loss * factor  # type: ignore[operator]  # one network has one loss
