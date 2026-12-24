"""How freely each neuron learns, and how far back its traces reach."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._callers import Closed
from .._credit._buffers import zeros
from .._handles import Handle, done
from .._library_calls import lend, quick, real, sizing, whole
from .._owned import at_home

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._types import FilePath, Floats


class NeuronPlasticity(Closed):
    """Let neurons learn as freely as what they are asked for agrees from step to step.

    Where it does, the neuron has something left to learn; where it points
    this way and that, the neuron is following noise, and its weights may
    move no more than by the share `least`. Call step() in place of the
    trainer's. rate is how much the latest gradient counts, and `full` the
    agreement at which a neuron learns freely.
    """

    def __init__(self, trainer: SignalTrainer, *, rate: float = 0.1, least: float = 0.1, full: float = 0.3) -> None:
        self._on(trainer)
        try:
            self._handle = Handle("pace", whole(trainer._neurons), whole(self._parameters()), real(rate), real(least), real(full))
        except ValueError as error:
            raise ValueError("NeuronPlasticity needs rate in (0, 1), least in [0, 1] and full in (0, 1]") from error

    def _on(self, trainer: SignalTrainer) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("plasticity runs on the CPU")
        self._trainer = trainer

    def _parameters(self) -> int:
        return sum((layer.inputs + 1) * layer.outputs for layer in self._trainer.network._layers)

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer) -> Self:
        """The plasticity that a file holds, for a trainer of the same network, which keeps the shares itself."""
        plasticity = cls.__new__(cls)
        plasticity._on(trainer)
        plasticity._handle = Handle.load("pace", path)
        number = plasticity._handle.number
        if (sizing("pace_neurons")(number), sizing("pace_parameters")(number)) != (trainer._neurons, plasticity._parameters()):
            raise ValueError("the file is of the plasticity of a network with other layers")
        return plasticity

    def save(self, path: FilePath) -> None:
        """Keep what is remembered of all lessons in a file, for load(). Keep the network too."""
        self._handle.save(path)

    def step(self, eta: float) -> None:
        """Weigh the gradient that the trainer's backward() left, and take its step."""
        trainer = self._trainer
        if trainer._gradients is None:
            raise RuntimeError("run the trainer's backward() first")
        for position, layer in enumerate(trainer.network._layers):
            if len(layer.plasticity) != (layer.inputs + 1) * layer.outputs:
                trainer.network.set_plasticity(position, 1.0)
        own = at_home(trainer.network).arrays()
        try:
            done(quick("pace_weigh")(self._handle.number, *lend(own._counts), *lend(own._cells), *lend(trainer._gradients)))
        except ValueError as error:
            raise ValueError("the network's layers must keep the shape they had when NeuronPlasticity began") from error
        trainer.step(eta)

    def shares(self, layer: int) -> Floats:
        """The share of a step that each of a layer's neurons takes."""
        own = self._trainer.network._layers[layer]
        return own.plasticity[own.inputs * own.outputs:]


class TraceTimescales(Closed):
    """Let each neuron's traces fade as slowly as its activity goes on to matter.

    For a trainer whose credit is by traces. Each neuron follows how well
    its own activity, fading by each of `decays`, foretells the signals that
    reach it, and fades its weights' traces by the best. Call update() after
    the trainer's backward().
    """

    def __init__(self, trainer: SignalTrainer, *, decays: Iterable[float] = (0.0, 0.5, 0.75, 0.9, 0.95, 0.99),
                 memory: float = 0.95) -> None:
        self._on(trainer)
        candidates = array("f", decays)
        try:
            self._handle = Handle("reach", whole(trainer._neurons), *lend(candidates), real(memory))
        except ValueError as error:
            raise ValueError("TraceTimescales needs decays in [0, 1] and a memory in [0, 1)") from error

    def _on(self, trainer: SignalTrainer) -> None:
        if trainer._credit != "traces":
            raise ValueError("TraceTimescales needs a trainer with credit='traces'")
        self._trainer = trainer
        trainer.keeps_signals = True

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer) -> Self:
        """The timescales that a file holds, for a trainer of a network with as many neurons. The trainer keeps its decays itself."""
        timescales = cls.__new__(cls)
        timescales._on(trainer)
        timescales._handle = Handle.load("reach", path)
        if sizing("reach_neurons")(timescales._handle.number) != trainer._neurons:
            raise ValueError("the file is of timescales for another number of neurons")
        return timescales

    def save(self, path: FilePath) -> None:
        """Keep what was found out so far in a file, for load()."""
        self._handle.save(path)

    def update(self) -> None:
        """Take in the trainer's latest block, and choose every neuron's decay."""
        trainer = self._trainer
        # These refuse unless a block has gone forward and backward.
        trainer.rates(0)
        trainer.layer_signals(0)
        assert trainer._rates is not None  # rates() has refused
        decays = zeros(trainer._neurons)
        widths = array("Q", [layer.outputs for layer in trainer.network._layers])
        try:
            done(quick("reach_choose")(self._handle.number, *lend(widths), whole(trainer._shape[1]), *lend(trainer._rates),
                                       *lend(trainer._asked), *lend(decays)))
        except ValueError as error:
            raise ValueError("the network's layers must keep the shape they had when TraceTimescales began") from error
        trainer.trace_decays = decays
