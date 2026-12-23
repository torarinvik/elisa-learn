"""Which weights matter for what was learned, and keeping those where they are."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, Literal

from .._arguments import _finite_fp32
from .._credit._buffers import copied, zeros
from .._layers import _cpu_backend

if TYPE_CHECKING:
    from collections.abc import Iterable

    from .._credit._signal_trainer import SignalTrainer
    from .._network import MultilayerGLE
    from .._types import LayerRecord, Numbers


def parameter_count(network: MultilayerGLE) -> int:
    """How many weights and biases a network has."""
    return sum((layer.inputs + 1) * layer.outputs for layer in network._layers)


def read_parameters(trainer: SignalTrainer) -> array[float]:
    """A network's weights and biases, each layer's in turn."""
    values = zeros(parameter_count(trainer.network))
    _cpu_backend().read_parameters(records(trainer), values)
    return values


def records(trainer: SignalTrainer) -> list[LayerRecord]:
    return trainer.network._cpu_bindings(trainer._timing["dt"])[0]


class Importance:
    """How much every weight and bias matters, from blocks that a SignalTrainer ran.

    Call observe() after the trainer's forward(), as often as there are
    blocks to look at; `values` then holds the averages, each layer's weights
    and then its biases.

    - kind="fisher": how much answers drawn from what the network predicts
      depend on it, the diagonal of its Fisher information. answers="normal"
      takes the outputs for means of unit variance, and "choice" for scores.
    - kind="sensitivity": how far it moves the outputs' length, which needs
      no idea of what they mean.
    """

    KINDS, ANSWERS = ("fisher", "sensitivity"), ("normal", "choice")

    def __init__(self, trainer: SignalTrainer, *, kind: Literal["fisher", "sensitivity"] = "fisher",
                 answers: Literal["normal", "choice"] = "normal", seed: int = 0) -> None:
        if kind not in self.KINDS or answers not in self.ANSWERS:
            raise ValueError(f"kind must be one of {', '.join(self.KINDS)} and answers of {', '.join(self.ANSWERS)}")
        if trainer.network.device != "cpu":
            raise ValueError("importance is measured on the CPU")
        self._trainer, self._kind, self._answers, self._seed = trainer, kind, answers, seed
        self._total, self._rows, self._seen = zeros(parameter_count(trainer.network)), 0, 0

    def observe(self, signals: Numbers | None = None) -> None:
        """Take in the trainer's latest block, through the signals given or those that `kind` says."""
        trainer, backend = self._trainer, _cpu_backend()
        if trainer._rates is None:
            raise RuntimeError("run the trainer's forward() first")
        if signals is None:
            rates = trainer.rates().cast("B").cast("f")
            signals = copied(rates)
            if self._kind == "fisher":
                backend.draw_signals(
                    rates, trainer._outputs, self._answers == "choice", self._seed, self._seen, signals)
        else:
            signals = copied(signals)
        bound = trainer.network._cpu_bindings(trainer._timing["dt"])
        if not backend.weigh_parameters(*bound, trainer._frames, trainer._rates, signals, self._total,
                                        self._kind == "sensitivity", trainer._block):
            raise ValueError("signals must match the block's rates, and the block must have no gates")
        self._rows += trainer._shape[1]
        self._seen += 1

    @property
    def values(self) -> array[float]:
        """The average importance of each weight and bias over the samples seen."""
        values = self._total[:]
        _cpu_backend().scale_values(values, 1.0 / max(1, self._rows))
        return values


class PathImportance:
    """How much every weight and bias matters, from what its moves gained while it learned.

    Let its step() take the trainer's. A weight whose moves lowered the loss
    much, for how far it went in all, is important. It costs a
    fraction of a step and needs no data once a task is done.
    """

    def __init__(self, trainer: SignalTrainer, *, damping: float = 0.1) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("importance is measured on the CPU")
        if not damping > 0.0:
            raise ValueError("damping must be positive")
        self._trainer, self._damping = trainer, damping
        self.restart()

    def restart(self) -> None:
        """Start on another task."""
        self._start = read_parameters(self._trainer)
        self._path = zeros(len(self._start))

    def step(self, eta: float) -> None:
        """Take the trainer's step, and note what it gained."""
        trainer = self._trainer
        before = read_parameters(trainer)
        gradients = trainer._gradients and trainer._gradients[:]
        trainer.step(eta)
        assert gradients is not None  # step() refuses to go without
        _cpu_backend().follow_path(records(trainer), before, gradients, trainer._batch, self._path)

    @property
    def values(self) -> array[float]:
        """The importance of each weight and bias so far: what it gained over the square of how far it went."""
        values = zeros(len(self._path))
        _cpu_backend().path_importance(self._path, self._start, read_parameters(self._trainer), self._damping, values)
        return values


class Protection:
    """Keep a network's important weights near what they were when it had learned something.

    After consolidate(), pull() draws each weight back toward that value as
    hard as it is important, after each step; `strength` says how hard in
    all. shield() instead makes weights the harder to move the more important
    they are, whatever way the network learns. keep is how much of what was
    important before still counts at the next consolidate().
    """
    keep: float

    def __init__(self, trainer: SignalTrainer, *, strength: float = 1.0, keep: float = 1.0) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("weights are protected on the CPU")
        self._trainer, self.keep = trainer, _finite_fp32(keep, "keep")
        self.strength = strength
        self.importance: array[float] = zeros(parameter_count(trainer.network))
        self._anchors: array[float] | None = None

    @property
    def strength(self) -> float:
        return self._strength

    @strength.setter
    def strength(self, value: float) -> None:
        value = _finite_fp32(value, "strength")
        if value < 0.0:
            raise ValueError("strength must not be negative")
        self._strength = value

    def consolidate(self, importance: Importance | PathImportance | Iterable[float]) -> None:
        """Hold on to what the network knows now. importance has a number for every weight and bias."""
        taken = array("f", getattr(importance, "values", importance))  # type: ignore[arg-type]  # numbers, both ways
        if len(taken) != len(self.importance):
            raise ValueError(f"importance must have {len(self.importance)} numbers")
        _cpu_backend().scale_values(self.importance, self.keep)
        _cpu_backend().add_scaled(self.importance, taken, 1.0)
        self._anchors = read_parameters(self._trainer)

    def pull(self, eta: float) -> None:
        """Draw the weights back after a step with learning rate `eta`."""
        if self._anchors is not None:
            _cpu_backend().pull_parameters(records(self._trainer), self._anchors, self.importance, eta * self._strength)

    def shield(self) -> None:
        """Let each weight take a share of every step from now on that is the smaller the more important it is."""
        shares = zeros(len(self.importance))
        _cpu_backend().guarded_shares(self.importance, self._strength, shares)
        first = 0
        for position, layer in enumerate(self._trainer.network._layers):
            size = (layer.inputs + 1) * layer.outputs
            self._trainer.network.set_plasticity(position, shares[first:first + size])
            first += size
