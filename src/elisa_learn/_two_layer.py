"""Two dense layers stepped together with fixed inputs and error signals."""

from __future__ import annotations

from typing import TYPE_CHECKING, SupportsIndex

from ._layers import DenseGLE, _cpu_backend, _record
from ._arguments import _matrix, _step_parameters

if TYPE_CHECKING:
    from ._types import Matrix


class TwoLayerGLE:
    """A hidden and output layer with one-step-delayed feedback."""

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, hidden: SupportsIndex, outputs: SupportsIndex,
                 hidden_weights: Matrix, output_weights: Matrix) -> None:
        self.hidden: DenseGLE = DenseGLE(batch, inputs, hidden, hidden_weights)
        self.output: DenseGLE = DenseGLE(batch, hidden, outputs, output_weights)

    def reset_state(self) -> None:
        """Reset both trajectories and preserve both sets of parameters."""
        self.hidden.reset_state()
        self.output.reset_state()

    def advance(self, inputs: Matrix, signals: Matrix, *, steps: SupportsIndex = 1, dt: float, tau_m: float,
                tau_r: float, eta: float) -> None:
        """Hold the external batch and output error signals fixed for all steps."""
        steps, dt, tau_m, tau_r, eta = _step_parameters(steps, dt, tau_m, tau_r, eta)
        hidden, output = self.hidden, self.output
        batch = _matrix(inputs, hidden.batch, hidden.inputs, "inputs")
        incoming = _matrix(signals, output.batch, output.outputs, "signals")
        first = hidden._state_buffers()
        second = output._state_buffers()
        if not set(map(id, first)).isdisjoint(map(id, second)):
            raise ValueError("hidden and output state buffers must be independent")
        if hidden.batch != output.batch or hidden.outputs != output.inputs:
            raise ValueError("hidden and output dimensions must agree at the connection")
        if not _cpu_backend().advance_pair(_record(hidden, first), _record(output, second),
                                 batch, incoming, hidden.batch, hidden.inputs,
                                 hidden.outputs, output.outputs, steps, dt, tau_m, tau_r, eta):
            raise ValueError("state buffers must match the layer dimensions")
