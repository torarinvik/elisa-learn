"""Batch imagined EVLE states without copying the live network's parameters."""

from array import array

from .._arguments import _matrix
from .._descent import _QUIET_ADAM

_EMPTY = array("f")
_SILENT = dict(deviation=0.0, rate=0.0, decay=0.0, seed=0, first_step=0)


class _LayerScratch:
    """Independent dynamic buffers for the active rows of one speculative layer."""

    def __init__(self, shape, capacity):
        self.inputs, self.outputs = shape
        self._neurons = tuple(memoryview(array("f", [0.0]) * (capacity * self.outputs)) for _ in range(4))
        self._feedback = memoryview(array("f", [0.0]) * (capacity * self.inputs))

    def prepare(self, live, states):
        length = len(states) * self.outputs
        soma, error, rates, errors = (buffer[:length] for buffer in self._neurons)
        for row, saved in enumerate(states):
            start = row * self.outputs
            soma[start:start + self.outputs] = saved
        return dict(weights=live.weights, bias=live.bias, soma=soma, error_state=error, rates=rates, errors=errors,
                    feedback=self._feedback[:len(states) * self.inputs], eta_scale=0.0, velocity=_EMPTY,
                    second_moment=_EMPTY, plasticity=_EMPTY)

    def state(self, row):
        offset = row * self.outputs
        return self._neurons[0][offset:offset + self.outputs]

    def rates(self, row):
        offset = row * self.outputs
        return self._neurons[2][offset:offset + self.outputs]


class _RolloutBatch:
    def __init__(self, network, beam_width, timing, *, capture_hidden=False):
        from .._layers import _cpu_backend

        self._backend = _cpu_backend()
        self._network = network
        self._capture_hidden = capture_hidden
        self._parameters = (timing["dt"], timing["tau_m"], timing["tau_r"], 0.0, 0.0, 1.0, 0.0, False,
                            _QUIET_ADAM, _SILENT, 1)
        self._shapes = tuple((layer.inputs, layer.outputs) for layer in network._layers)
        # A reordered or duplicated child must never overwrite a sibling's parent row.
        self._arenas = tuple(tuple(_LayerScratch(shape, beam_width) for shape in self._shapes) for _ in range(2))
        self._destination = 0
        self._silence = memoryview(array("f", [0.0]) * (beam_width * self._shapes[-1][1]))

    def start(self):
        """Refresh only small layer metadata, then read the live row without advancing it."""
        live = self._network._layers
        if tuple((layer.inputs, layer.outputs) for layer in live) != self._shapes:
            raise RuntimeError("predictor layer shapes changed; make a new planner")
        if any(layer.backward_weights is not None for layer in live):
            raise ValueError("planning expects a forward-only successor predictor")
        self._models = self._network._models(self._parameters[0])
        self._destination = 0
        rates = (tuple(live[-2].rates), tuple(live[-1].rates)) if self._capture_hidden else tuple(live[-1].rates)
        return tuple(memoryview(layer.soma) for layer in live), rates

    def advance(self, observations, parent_states):
        """Copy each survivor's membrane state into one scratch row and advance those rows once."""
        rows = len(observations)
        inputs = _matrix(observations, rows, self._shapes[0][0], "imagined observations")
        scratch_layers = self._arenas[self._destination]
        self._destination = 1 - self._destination
        records = [scratch.prepare(live, states)
                   for scratch, live, states in zip(scratch_layers, self._network._layers, zip(*parent_states))]
        silence = self._silence[:rows * self._shapes[-1][1]]
        valid = self._backend.advance_sequence(records, self._models, inputs, silence, _EMPTY,
                                               len(records), rows, 1, *self._parameters)
        if not valid:
            raise RuntimeError("the CPU backend refused the imagined batch")
        return [(tuple(layer.state(row) for layer in scratch_layers), self._activities(scratch_layers, row))
                for row in range(rows)]

    def _activities(self, layers, row):
        readout = tuple(layers[-1].rates(row))
        return (tuple(layers[-2].rates(row)), readout) if self._capture_hidden else readout
