"""One place from which to set how a network learns."""

from __future__ import annotations

from array import array
from ctypes import Structure, byref, c_char_p, c_double, c_uint32, c_uint64
from os import fsencode
from typing import TYPE_CHECKING, Any, NamedTuple, Protocol

from .._callers import Closed, Uncopied, sharing
from .._handles import Handle, done
from .._library_calls import count, lend, measuring, quick, real, sizing
from .._owned import at_home
from .._workflow import _shape
from ._importance import Protection, read_parameters

if TYPE_CHECKING:
    from typing_extensions import Self

    from .._credit._signal_trainer import SignalTrainer
    from .._types import FilePath


class _Named(Structure):
    """`ElisaLearnControl`."""

    _fields_ = [("kind", c_uint32), ("layer", c_uint32), ("value", c_double)]


class _State(Structure):
    """`ElisaLearnControlState`."""

    _fields_ = [("control", _Named), ("least", c_double), ("most", c_double)]


class _Change(Structure):
    """`ElisaLearnControlChange`."""

    _fields_ = [("control", _Named), ("before", c_double)]


class _Controlled(Structure):
    """`ElisaLearnControlled`."""

    _fields_ = [("controls", c_uint64), ("guard", c_uint64), ("trainer", c_uint64)]


# What the library calls 0, 1 and so on, and what each of them does. The last is one for every layer.
_KINDS = (
    ("learning_rate", "how far a step goes along the gradient"),
    ("update_limit", "the longest way one step may move all weights together, or zero for any"),
    ("protection", "how hard important weights are drawn back to what they were"),
    ("trace_decay", "what the traces of earlier activity keep from step to step"),
    ("layer_{}", "what the learning rate of this layer is multiplied by"),
)


def _name(control: _Named) -> str:
    return _KINDS[control.kind][0].format(control.layer)


class Control(NamedTuple):
    """One setting: what it is now, the least and the most it may be, and what it does."""

    value: float
    least: float
    most: float
    meaning: str


class Stepping(Protocol):
    """Whatever takes the steps: a trainer, or what stands before it, such as a NeuronPlasticity."""

    def step(self, eta: float) -> object: ...


class Controls(Uncopied, Closed):
    """What another program, such as an agent, may set about how a trainer learns.

    Give it a SignalTrainer, or an object with its step(), and any
    Protection of the network's, and let it take the steps:

        controls = Controls(trainer, learning_rate=0.01, protection=protection)
        controls.set(learning_rate=0.003, update_limit=0.5)
        trainer.forward(inputs); trainer.backward(signals); controls.step()

    settings() lists every control with its bounds and meaning. `changes`
    records what was set, and save() keeps it. trial() gives controls of a copy of the network, to
    try settings on, and adopt() takes over what a trial learned.
    """

    _own_copy = "its trial()"
    trainer: SignalTrainer
    protection: Protection | None
    latest_change: float | None

    def __init__(self, trainer: SignalTrainer, *, learning_rate: float, protection: Protection | None = None,
                 steps: Stepping | None = None) -> None:
        self._on(trainer, protection, steps)
        try:
            self._handle = Handle("controls", *at_home(trainer.network).lent(), c_uint64(self._guard()), real(learning_rate))
        except ValueError as error:
            raise ValueError("learning_rate must be a number from 0 up") from error

    def _on(self, trainer: SignalTrainer, protection: Protection | None, steps: Stepping | None) -> None:
        if trainer.network.device != "cpu":
            raise ValueError("controls take their steps on the CPU")
        self.trainer, self.protection = trainer, protection
        self._steps = trainer if steps is None else steps
        self.latest_change = None

    def _guard(self) -> int:
        return 0 if self.protection is None else self.protection._handle.key

    def _lent(self) -> tuple[Any, ...]:
        """The controls with what they are of, as the library takes them."""
        own = _Controlled(self._handle.key, self._guard(), self.trainer._held().key)
        return byref(own), *at_home(self.trainer.network).lent()

    @classmethod
    def load(cls, path: FilePath, trainer: SignalTrainer, *, keep: float = 1.0, steps: Stepping | None = None) -> Self:
        """The controls that a file holds, for a trainer of the same network, with their protection, whose `keep` you say again."""
        controls, guard = array("Q", (0,)), array("Q", (0,))
        done(quick("controls_load")(c_char_p(fsencode(path)), *lend(controls), *lend(guard)))
        found = cls.__new__(cls)
        found._handle = Handle.adopted("controls", controls[0])
        found._on(trainer, Protection._over(trainer, Handle.adopted("guard", guard[0]), keep) if guard[0] else None, steps)
        return found

    def save(self, path: FilePath) -> None:
        """Keep the settings, the changes and what is protected in a file, for load(). Keep the network too."""
        self._handle.does("save", c_uint64(self._guard()), c_char_p(fsencode(path)))

    @property
    def changes(self) -> tuple[tuple[str, float, float], ...]:
        """What was set so far, in turn: the control's name, and its value before and after."""
        changes = (_Change * sizing("controls_changes")(self._handle.number))()
        self._handle.does("read_changes", changes, count(len(changes)))
        return tuple((_name(change.control), change.before, change.control.value) for change in changes)

    def settings(self) -> dict[str, Control]:
        """Every control there is, by name."""
        states, found = (_State * (len(_KINDS) - 1 + len(self.trainer.network._layers)))(), array("Q", (0,))
        done(quick("controls_settings")(*self._lent(), states, count(len(states)), *lend(found)))
        return {_name(state.control): Control(state.control.value, state.least, state.most, _KINDS[state.control.kind][1])
                for state in states[:found[0]]}

    def set(self, **values: float) -> None:
        """Change some controls, all of them or, where one is out of bounds, none."""
        known, names, refused = self.settings(), list(values), array("Q", (0,))
        wanted = (_Named * len(names))(*(_asked(name, value) for name, value in values.items()))
        if quick("controls_set")(*self._lent(), wanted, count(len(names)), *lend(refused)):
            name = names[refused[0]]
            if name not in known:
                raise ValueError(f"unknown control {name!r}; choose one of {', '.join(known)}")
            raise ValueError(f"{name} must be from {known[name].least} to {known[name].most}")
        self._show()

    def _show(self) -> None:
        """Let the network and the trainer tell what the library has set of theirs."""
        trainer = self.trainer
        at_home(trainer.network).show_scales()
        if trainer._credit == "traces":
            trainer._trace_decays = array("f", trainer._held().lent("ff")[1])

    def step(self) -> float:
        """Take a step as the controls say, and return how far it would have moved the weights without a limit."""
        before, moved = read_parameters(self.trainer), array("d", (0.0,))
        self._steps.step(measuring("controls_learning_rate")(self._handle.number))
        self._handle.does("follow", c_uint64(self._guard()), *at_home(self.trainer.network).lent(), *lend(before), *lend(moved))
        self.latest_change = moved[0]
        return moved[0]

    def trial(self) -> Controls:
        """The same controls of a copy of the network, which learns apart from this one."""
        trainer, trial = self.trainer.on(self.trainer.network.copy()), sharing(self)
        trial.trainer = trial._steps = trainer
        number = array("Q", (0,))
        self._handle.does("copy", *lend(number))
        trial._handle = Handle.adopted("controls", number[0])
        if self.protection is not None:
            trial.protection = self.protection._for(trainer)
        return trial

    def adopt(self, trial: Controls) -> None:
        """Take over the weights and the controls of a trial."""
        network, learned = self.trainer.network, trial.trainer.network
        if _shape(network) != _shape(learned):
            raise ValueError("the trial's network has other layers by now")
        done(quick("controls_adopt")(*self._lent(), *trial._lent()), refusal="these are not a trial of the controls")
        self._show()
        network.load_state_dict(learned.state_dict())


def _asked(name: str, value: float) -> _Named:
    """A control of this name, of a kind that the library does not know where there is none."""
    kinds = {kind: number for number, (kind, _) in enumerate(_KINDS[:-1])}
    layer = name[6:]
    if name.startswith("layer_") and layer.isdecimal() and str(int(layer)) == layer and int(layer) < 2**32:
        return _Named(len(kinds), int(layer), value)
    return _Named(kinds.get(name, len(_KINDS)), 0, value)
