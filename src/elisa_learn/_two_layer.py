"""Two dense layers stepped together with fixed inputs and error signals."""

from __future__ import annotations

from ctypes import byref
from typing import TYPE_CHECKING, Any, SupportsIndex

from ._arguments import _matrix, _step_parameters
from ._layers import DenseGLE
from ._library_calls import lend, quick, whole
from ._network import MultilayerGLE
from ._owned import at_home
from .networks._dense_network import Rule

if TYPE_CHECKING:
    from ._types import Matrix


class TwoLayerGLE:
    """A hidden and output layer with one-step-delayed feedback."""

    def __init__(self, batch: SupportsIndex, inputs: SupportsIndex, hidden: SupportsIndex, outputs: SupportsIndex,
                 hidden_weights: Matrix, output_weights: Matrix) -> None:
        self.network: MultilayerGLE = MultilayerGLE([DenseGLE(batch, inputs, hidden, hidden_weights),
                                                     DenseGLE(batch, hidden, outputs, output_weights)])

    def __setstate__(self, state: dict[str, Any]) -> None:
        # Those written before had two layers and no network.
        self.network = state["network"] if "network" in state else MultilayerGLE([state["hidden"], state["output"]])

    @property
    def hidden(self) -> DenseGLE:
        return self.network._layers[0]

    @property
    def output(self) -> DenseGLE:
        return self.network._layers[1]

    def reset_state(self) -> None:
        """Reset both trajectories and preserve both sets of parameters."""
        self.network.reset_state()

    def advance(self, inputs: Matrix, signals: Matrix, *, steps: SupportsIndex = 1, dt: float, tau_m: float,
                tau_r: float, eta: float) -> None:
        """Hold the external batch and output error signals fixed for all steps."""
        steps, dt, tau_m, tau_r, eta = _step_parameters(steps, dt, tau_m, tau_r, eta)
        hidden, output = self.hidden, self.output
        batch = _matrix(inputs, hidden.batch, hidden.inputs, "inputs")
        incoming = _matrix(signals, output.batch, output.outputs, "signals")
        rule = Rule(dt=dt, tau_m=tau_m, tau_r=tau_r, eta=eta, second_decay=0.999, epsilon=1e-8, threads=1)
        if quick("network_advance_coupled")(*at_home(self.network).lent(), byref(rule), *lend(batch), *lend(incoming), whole(steps)):
            raise ValueError("the layers may have nothing but weights and biases that learn, and dt at most tau_m and tau_r")
