"""Which weights matter for what was learned, and keeping those where they are."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_double, c_uint32, c_uint64
from typing import TYPE_CHECKING, Any, Literal

from .._arguments import _finite_fp32
from .._callers import Closed, ShownArray
from .._credit._buffers import copied, zeros
from .._handles import Handle, done
from .._library_calls import choice, fields, lend, measuring, quick, real, sizing, whole
from .._owned import at_home

if TYPE_CHECKING:
    from collections.abc import Iterable

    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._network import MultilayerGLE
    from .._types import FilePath, Numbers


def parameter_count(network: MultilayerGLE) -> int:
    """How many weights and biases a network has."""
    return sum((layer.inputs + 1) * layer.outputs for layer in network._layers)


def read_parameters(trainer: SignalTrainer) -> array[float]:
    """A network's weights and biases, each layer's in turn."""
    values = zeros(parameter_count(trainer.network))
    done(quick("parameters_read")(*lent_network(trainer), *lend(values)))
    return values


class _Block(Structure):
    """`ElisaLearnCreditBlock`."""

    _fields_ = [*fields(c_double, "dt", "tau_m", "tau_r"), *fields(c_uint64, "steps", "rows"), *fields(c_uint32, "fresh", "threads")]


def _latest(trainer: SignalTrainer) -> tuple[Any, ...]:
    """The trainer's latest block, as the library takes it: its shape, its inputs, how long its steps lasted and all its rates."""
    timing, block, (steps, rows) = trainer._timing, trainer._block, trainer._shape
    shape = _Block(timing["dt"], timing["tau_m"], timing["tau_r"], steps, rows, 0, trainer._threads)
    return byref(shape), *lend(trainer._frames), *lend(block["elapsed"]), *lend(trainer._rates)


class Importance(Closed):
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
        self._on(trainer)
        self._handle = Handle("weighing", *lend(at_home(trainer.network).arrays()._counts), choice(self.KINDS.index(kind)),
                              choice(self.ANSWERS.index(answers)), whole(seed))

    def _on(self, trainer: SignalTrainer) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("importance is measured on the CPU")
        self._trainer = trainer

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer) -> Self:
        """What a file holds, for a trainer of the same network, whose blocks it goes on to take in."""
        found = cls.__new__(cls)
        found._on(trainer)
        found._handle = Handle.load("weighing", path)
        if sizing("weighing_parameters")(found._handle.number) != parameter_count(trainer.network):
            raise ValueError("the file is about a network with other layers")
        return found

    def save(self, path: FilePath) -> None:
        """Keep what was found out so far in a file, for load(). Keep the network too."""
        self._handle.save(path)

    def observe(self, signals: Numbers | None = None) -> None:
        """Take in the trainer's latest block, through the signals given or those that `kind` says."""
        trainer = self._trainer
        if trainer._rates is None:
            raise RuntimeError("run the trainer's forward() first")
        given = array("f") if signals is None else copied(signals)
        if len(trainer._block["gates"]) or signals is not None and len(given) != len(trainer.signals):
            raise ValueError("signals must match the block's rates, and the block must have no gates")
        done(quick("weighing_observe")(self._handle.number, *lent_network(trainer), *_latest(trainer), *lend(given)))

    @property
    def values(self) -> array[float]:
        """The average importance of each weight and bias over the samples seen."""
        values = zeros(parameter_count(self._trainer.network))
        done(quick("weighing_values")(self._handle.number, *lend(values)))
        return values


def _guard(trainer: SignalTrainer, handle: Handle) -> Handle:
    """A guard of the library's, which must be of a network with as many weights and biases."""
    if sizing("guard_parameters")(handle.number) != parameter_count(trainer.network):
        raise ValueError("the file is about a network with other layers")
    return handle


def lent_network(trainer: SignalTrainer) -> tuple[Any, ...]:
    """The trainer's network, as the library takes it."""
    own = at_home(trainer.network).arrays()
    return *lend(own._counts), *lend(own._cells)


class PathImportance(Closed):
    """How much every weight and bias matters, from what its moves gained while it learned.

    Let its step() take the trainer's. A weight whose moves lowered the loss
    much, for how far it went in all, is important. It costs a
    fraction of a step and needs no data once a task is done.
    """

    def __init__(self, trainer: SignalTrainer, *, damping: float = 0.1) -> None:
        self._on(trainer, damping)
        self._handle = Handle("guard", *lent_network(trainer), real(0.0), choice(1))

    def _on(self, trainer: SignalTrainer, damping: float) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("importance is measured on the CPU")
        if not damping > 0.0:
            raise ValueError("damping must be positive")
        self._trainer, self._damping = trainer, damping

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer, *, damping: float = 0.1) -> Self:
        """The record that a file holds, for a trainer of the same network, which goes on from there."""
        found = cls.__new__(cls)
        found._on(trainer, damping)
        found._handle = _guard(trainer, Handle.load("guard", path))
        if not sizing("guard_records")(found._handle.number):
            raise ValueError("the file is of a Protection, which records nothing")
        return found

    def save(self, path: FilePath) -> None:
        """Keep what was recorded so far in a file, for load(). Keep the network too."""
        self._handle.save(path)

    def restart(self) -> None:
        """Start on another task."""
        done(quick("guard_restart")(self._handle.number, *lent_network(self._trainer)))

    def step(self, eta: float) -> None:
        """Take the trainer's step, and note what it gained."""
        trainer = self._trainer
        before = read_parameters(trainer)
        gradients = trainer._gradients and trainer._gradients[:]
        trainer.step(eta)
        assert gradients is not None  # step() refuses to go without
        done(quick("guard_follow")(self._handle.number, *lent_network(trainer), *lend(before), *lend(gradients)))

    @property
    def values(self) -> array[float]:
        """The importance of each weight and bias so far: what it gained over the square of how far it went."""
        values = zeros(parameter_count(self._trainer.network))
        done(quick("guard_gained")(self._handle.number, *lent_network(self._trainer), real(self._damping), *lend(values)))
        return values


class Protection(Closed):
    """Keep a network's important weights near what they were when it had learned something.

    After consolidate(), pull() draws each weight back toward that value as
    hard as it is important, after each step; `strength` says how hard in
    all. shield() instead makes weights the harder to move the more important
    they are, whatever way the network learns. keep is how much of what was
    important before still counts at the next consolidate().
    """
    keep: float

    def __init__(self, trainer: SignalTrainer, *, strength: float = 1.0, keep: float = 1.0) -> None:
        self._on(trainer, keep)
        self._handle = Handle("guard", *lent_network(trainer), real(0.0), choice(0))
        self.strength = strength

    def _on(self, trainer: SignalTrainer, keep: float) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("weights are protected on the CPU")
        self._trainer, self.keep = trainer, _finite_fp32(keep, "keep")

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer, *, keep: float = 1.0) -> Self:
        """The protection that a file holds, for a trainer of the same network. Its strength comes from the file too."""
        protection = cls.__new__(cls)
        protection._on(trainer, keep)
        protection._handle = _guard(trainer, Handle.load("guard", path))
        return protection

    def save(self, path: FilePath) -> None:
        """Keep in a file what is held on to, and how hard, for load(). Keep the network too."""
        self._handle.save(path)

    def _for(self, trainer: SignalTrainer) -> Protection:
        """The same protection for a copy of the network, which goes its own way from here."""
        other = type(self).__new__(type(self))
        other.__dict__.update(self.__dict__)
        other._on(trainer, self.keep)
        other._handle = Handle("guard", self._handle.number, how="copy")
        return other

    @property
    def strength(self) -> float:
        return measuring("guard_strength")(self._handle.number)

    @strength.setter
    def strength(self, value: float) -> None:
        value = _finite_fp32(value, "strength")
        if value < 0.0:
            raise ValueError("strength must not be negative")
        done(quick("guard_strengthen")(self._handle.number, real(value)))

    @property
    def importance(self) -> array[float]:
        """How important each weight and bias is by now, each layer's weights and then its biases."""
        values = zeros(parameter_count(self._trainer.network))
        done(quick("guard_importance")(self._handle.number, *lend(values)))
        return ShownArray(values, "give consolidate() the numbers you want")

    def consolidate(self, importance: Importance | PathImportance | Iterable[float]) -> None:
        """Hold on to what the network knows now. importance has a number for every weight and bias, none of them negative."""
        taken = array("f", getattr(importance, "values", importance))  # type: ignore[arg-type]  # numbers, both ways
        wanted = parameter_count(self._trainer.network)
        if len(taken) != wanted:
            raise ValueError(f"importance must have {wanted} numbers")
        try:
            done(quick("guard_hold")(self._handle.number, *lent_network(self._trainer), *lend(taken), real(self.keep)))
        except ValueError as error:
            raise ValueError("importance and keep must be finite and not negative") from error

    def pull(self, eta: float) -> None:
        """Draw the weights back after a step with learning rate `eta`."""
        done(quick("guard_pull")(self._handle.number, *lent_network(self._trainer), real(eta)))

    def shield(self) -> None:
        """Let each weight take a share of every step from now on that is the smaller the more important it is."""
        network = self._trainer.network
        shares, first = zeros(parameter_count(network)), 0
        done(quick("guard_shares")(self._handle.number, *lend(shares)))
        for position, layer in enumerate(network._layers):
            size = (layer.inputs + 1) * layer.outputs
            network.set_plasticity(position, shares[first:first + size])
            first += size
