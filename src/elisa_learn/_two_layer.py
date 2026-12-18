"""Two dense layers stepped together with fixed inputs and error signals."""
from ._layers import DenseGLE, _cpu_backend, _record
from ._arguments import _matrix, _step_parameters


class TwoLayerGLE:
    """A hidden and output layer with one-step-delayed feedback."""

    def __init__(self, batch, inputs, hidden, outputs, hidden_weights, output_weights):
        self.hidden = DenseGLE(batch, inputs, hidden, hidden_weights)
        self.output = DenseGLE(batch, hidden, outputs, output_weights)

    def reset_state(self):
        """Reset both trajectories and preserve both sets of parameters."""
        self.hidden.reset_state()
        self.output.reset_state()

    def advance(self, inputs, signals, *, steps=1, dt, tau_m, tau_r, eta):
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
