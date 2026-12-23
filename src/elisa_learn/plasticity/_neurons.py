"""How freely each neuron learns, and how far back its traces reach."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from .._credit._buffers import zeros
from .._handles import Handle, done
from .._layers import _cpu_backend
from .._library_calls import lend, quick, real, sizing, whole

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._types import FilePath, Floats, LentRecord


class NeuronPlasticity:
    """Let neurons learn as freely as what they are asked for agrees from step to step.

    Where it does, the neuron has something left to learn; where it points
    this way and that, the neuron is following noise, and its weights may
    move no more than by the share `least`. Call step() in place of the
    trainer's. rate is how much the latest gradient counts, and `full` the
    agreement at which a neuron learns freely.
    """

    def __init__(self, trainer: SignalTrainer, *, rate: float = 0.1, least: float = 0.1, full: float = 0.3) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("plasticity runs on the CPU")
        if not 0.0 < rate < 1.0 or not 0.0 <= least <= 1.0 or not 0.0 < full <= 1.0:
            raise ValueError("NeuronPlasticity needs rate in (0, 1), least in [0, 1] and full in (0, 1]")
        self._trainer = trainer
        self._rule: LentRecord = {"rate": rate, "least": least, "full": full}
        # Averages of the gradients, one of their squares for each neuron, and what is remembered of all lessons.
        parameters = sum((layer.inputs + 1) * layer.outputs for layer in trainer.network._layers)
        self._averages: LentRecord = {"means": zeros(parameters), "powers": zeros(trainer._neurons)}
        self._track = array("d", [0.0, 0.0])

    def step(self, eta: float) -> None:
        """Weigh the gradient that the trainer's backward() left, and take its step."""
        trainer = self._trainer
        layers: LentRecord = []
        if trainer._gradients is None:
            raise RuntimeError("run the trainer's backward() first")
        for position, layer in enumerate(trainer.network._layers):
            if len(layer.plasticity) != (layer.inputs + 1) * layer.outputs:
                trainer.network.set_plasticity(position, 1.0)
            layers.append({"neurons": layer.outputs, "plasticity": layer.plasticity})
        if not _cpu_backend().weigh_neurons(layers, trainer._gradients, self._averages, self._track, self._rule):
            raise ValueError("the network's layers must keep the shape they had when NeuronPlasticity began")
        trainer.step(eta)

    def shares(self, layer: int) -> Floats:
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
