"""How freely each neuron learns, and how far back its traces reach."""

from __future__ import annotations

from array import array

from .._credit._buffers import zeros
from .._layers import _cpu_backend


class NeuronPlasticity:
    """Let neurons learn as freely as what they are asked for agrees from step to step.

    Where it does, the neuron has something left to learn; where it points
    this way and that, the neuron is following noise, and its weights may
    move no more than by the share `least`. Call step() in place of the
    trainer's. rate is how much the latest gradient counts, and `full` the
    agreement at which a neuron learns freely.
    """

    def __init__(self, trainer, *, rate=0.1, least=0.1, full=0.3):
        if trainer.network.device != "cpu":
            raise ValueError("plasticity runs on the CPU")
        if not 0.0 < rate < 1.0 or not 0.0 <= least <= 1.0 or not 0.0 < full <= 1.0:
            raise ValueError("NeuronPlasticity needs rate in (0, 1), least in [0, 1] and full in (0, 1]")
        self._trainer, self._rate, self._least, self._full = trainer, rate, least, full
        layers = trainer.network._layers
        self._means = [zeros((layer.inputs + 1) * layer.outputs) for layer in layers]
        self._powers = [zeros(layer.outputs) for layer in layers]
        self._seen, self._noise = 0, 0.0

    def step(self, eta):
        """Weigh the gradient that the trainer's backward() left, and take its step."""
        trainer, backend = self._trainer, _cpu_backend()
        if trainer._gradients is None:
            raise RuntimeError("run the trainer's backward() first")
        self._seen += 1
        rate = max(self._rate, 1.0 / self._seen)
        # What an average of gradients that share nothing keeps of their size.
        self._noise = (1.0 - rate) ** 2 * self._noise + rate ** 2
        agreement = dict(rate=rate, floor=min(self._noise, 0.99), least=1.0 if self._seen < 5 else self._least,
                         full=self._full)
        gradients, first = memoryview(trainer._gradients), 0
        for position, layer in enumerate(trainer.network._layers):
            size = len(self._means[position])
            if len(layer.plasticity) != size:
                trainer.network.set_plasticity(position, 1.0)
            backend.weigh_agreement(gradients[first:first + size], self._means[position], self._powers[position],
                                    layer.plasticity, agreement)
            first += size
        trainer.step(eta)

    def shares(self, layer):
        """The share of a step that each of a layer's neurons takes."""
        own = self._trainer.network._layers[layer]
        return own.plasticity[own.inputs * own.outputs:]


class TraceTimescales:
    """Let each neuron's traces fade as slowly as its activity goes on to matter.

    For a trainer whose credit is by traces. Each neuron follows how well
    its own activity, fading by each of `decays`, foretells the signals that
    reach it, and fades its weights' traces by the best. Call update() after
    the trainer's backward().
    """

    def __init__(self, trainer, *, decays=(0.0, 0.5, 0.75, 0.9, 0.95, 0.99), memory=0.95):
        if trainer._credit != "traces":
            raise ValueError("TraceTimescales needs a trainer with credit='traces'")
        self._trainer, self._candidates, self._memory = trainer, array("f", decays), memory
        if not len(self._candidates) or not all(0.0 <= decay <= 1.0 for decay in self._candidates):
            raise ValueError("decays must be in [0, 1]")
        if not 0.0 <= memory < 1.0:
            raise ValueError("memory must be in [0, 1)")
        trainer.keeps_signals = True
        size = trainer._neurons * len(self._candidates)
        self._products, self._squares = array("d", bytes(8 * size)), array("d", bytes(8 * size))

    def update(self):
        """Take in the trainer's latest block, and choose every neuron's decay."""
        trainer, decays = self._trainer, zeros(0)
        products, squares, first = memoryview(self._products), memoryview(self._squares), 0
        for position, layer in enumerate(trainer.network._layers):
            own, last = zeros(layer.outputs), first + layer.outputs * len(self._candidates)
            rates, asked = (view(position).cast("B").cast("f") for view in (trainer.rates, trainer.layer_signals))
            _cpu_backend().weigh_decays(rates, asked, trainer._batch, self._candidates, products[first:last],
                                        squares[first:last], self._memory, own)
            decays.extend(own)
            first = last
        trainer.trace_decays = decays
