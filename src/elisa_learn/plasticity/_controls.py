"""One place from which to set how a network learns."""

from __future__ import annotations

from array import array
from math import inf
from typing import TYPE_CHECKING, NamedTuple, Protocol

from .._callers import Uncopied, sharing
from .._handles import done
from .._library_calls import lend, quick, real
from ._importance import lent_network, read_parameters

if TYPE_CHECKING:
    from .._credit._signal_trainer import SignalTrainer
    from ._importance import Protection


class Control(NamedTuple):
    """One setting: what it is now, the least and the most it may be, and what it does."""

    value: float
    least: float
    most: float
    meaning: str


class Stepping(Protocol):
    """Whatever takes the steps: a trainer, or what stands before it, such as a NeuronPlasticity."""

    def step(self, eta: float) -> object: ...


class Controls(Uncopied):
    """What another program, such as an agent, may set about how a trainer learns.

    Give it a SignalTrainer, or an object with its step(), and any
    Protection of the network's, and let it take the steps:

        controls = Controls(trainer, learning_rate=0.01, protection=protection)
        controls.set(learning_rate=0.003, update_limit=0.5)
        trainer.forward(inputs); trainer.backward(signals); controls.step()

    settings() lists every control with its bounds and meaning. `changes`
    records what was set. trial() gives controls of a copy of the network, to
    try settings on, and adopt() takes over what a trial learned.
    """

    _own_copy = "its trial()"
    trainer: SignalTrainer
    protection: Protection | None

    _LIMITS = {
        "learning_rate": (0.0, inf, "how far a step goes along the gradient"),
        "protection": (0.0, inf, "how hard important weights are drawn back to what they were"),
        "trace_decay": (0.0, 1.0, "what the traces of earlier activity keep from step to step"),
        "update_limit": (0.0, inf, "the longest way one step may move all weights together, or zero for any"),
    }

    def __init__(self, trainer: SignalTrainer, *, learning_rate: float, protection: Protection | None = None,
                 steps: Stepping | None = None) -> None:
        self.trainer, self.protection = trainer, protection
        self._steps = trainer if steps is None else steps
        self._update_limit = 0.0
        self.changes: list[tuple[str, float, float]] = []
        self.latest_change: float | None = None
        self._learning_rate = float(learning_rate)

    def settings(self) -> dict[str, Control]:
        """Every control there is, by name."""
        names = ["learning_rate", "update_limit"]
        if self.protection is not None:
            names.append("protection")
        if self.trainer._credit == "traces":
            names.append("trace_decay")
        limits = {name: self._LIMITS[name] for name in names}
        limits.update((f"layer_{position}", (0.0, inf, "what the learning rate of this layer is multiplied by"))
                     for position in range(len(self.trainer.network._layers)))
        return {name: Control(self._value(name), *limit) for name, limit in limits.items()}

    def _value(self, name: str) -> float:
        if name == "protection" and self.protection is not None:
            return self.protection.strength
        if name == "trace_decay":
            return sum(self.trainer.trace_decays) / len(self.trainer.trace_decays)
        if name.startswith("layer_"):
            return self.trainer.network._layers[int(name[6:])].eta_scale
        return getattr(self, "_" + name)

    def set(self, **values: float) -> None:
        """Change some controls, all of them or, where one is out of bounds, none."""
        known = self.settings()
        for name, value in values.items():
            if name not in known:
                raise ValueError(f"unknown control {name!r}; choose one of {', '.join(known)}")
            if not known[name].least <= value <= known[name].most or value == inf:
                raise ValueError(f"{name} must be from {known[name].least} to {known[name].most}")
        for name, value in values.items():
            self.changes.append((name, known[name].value, value))
            self._set(name, value)

    def _set(self, name: str, value: float) -> None:
        if name == "protection" and self.protection is not None:
            self.protection.strength = value
        elif name == "trace_decay":
            self.trainer.trace_decays = value
        elif name.startswith("layer_"):
            self.trainer.network.set_eta_scale(int(name[6:]), value)
        else:
            setattr(self, "_" + name, float(value))

    def step(self) -> float:
        """Take a step as the controls say, and return how far it would have moved the weights without a limit."""
        before = read_parameters(self.trainer)
        self._steps.step(self._learning_rate)
        if self.protection is not None:
            self.protection.pull(self._learning_rate)
        moved = array("d", (0.0,))
        done(quick("parameters_limit")(*lent_network(self.trainer), *lend(before), real(self._update_limit or inf), *lend(moved)))
        self.latest_change = moved[0]
        return moved[0]

    def trial(self) -> Controls:
        """The same controls of a copy of the network, which learns apart from this one."""
        trainer, trial = self.trainer.on(self.trainer.network.copy()), sharing(self)
        trial.trainer = trial._steps = trainer
        trial.changes = list(self.changes)
        if self.protection is not None:
            trial.protection = self.protection._for(trainer)
        return trial

    def adopt(self, trial: Controls) -> None:
        """Take over the weights and the controls of a trial."""
        self.trainer.network.load_state_dict(trial.trainer.network.state_dict())
        values = {name: control.value for name, control in trial.settings().items()}
        self.set(**{name: value for name, value in values.items() if value != self.settings()[name].value})
