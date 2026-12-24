"""Which optimizer a successor predictor has learned by, so that its files can say it."""

from __future__ import annotations

from ctypes import Structure, c_double, c_uint32
from typing import TYPE_CHECKING, NamedTuple

from .._arguments import _finite_fp32
from .._descent import _DEFAULT_ADAM

if TYPE_CHECKING:
    from .._types import Dynamics, Optimizer


class SuccessorRule(Structure):
    """`ElisaLearnSuccessorRule`."""

    _fields_ = [*((name, c_double) for name in ("dt", "tau_m", "tau_r", "eta", "momentum", "second_decay", "epsilon")),
                ("adam", c_uint32), ("threads", c_uint32)]


class LearningRule(NamedTuple):
    """An optimizer with its settings in FP32, as `ElisaLearnSuccessorRule` has them."""

    optimizer: Optimizer
    momentum: float = 0.0
    second_decay: float = 0.0
    epsilon: float = 0.0

    @classmethod
    def of_file(cls, optimizer: Optimizer, momentum: float, second_decay: float, epsilon: float) -> LearningRule:
        """The rule in a file, whose settings are FP64."""
        return cls(optimizer, _finite_fp32(momentum, "the file's momentum"), _finite_fp32(second_decay, "the file's second decay"),
                   _finite_fp32(epsilon, "the file's epsilon"))

    def by(self, dt: float, tau_m: float, tau_r: float, eta: float) -> SuccessorRule:
        """What the library takes for a call that learns at this rate."""
        adam = self.optimizer == "adam"
        _, second_decay, epsilon = self[1:] if adam else _DEFAULT_ADAM
        return SuccessorRule(dt, tau_m, tau_r, eta, self.momentum, second_decay, epsilon, adam, 1)

    @property
    def moments(self) -> int:
        """How many moments each weight has under it."""
        return 2 if self.optimizer == "adam" else int(self.momentum != 0.0)


def rule_of(timing: Dynamics) -> SuccessorRule:
    """How a predictor integrates, which learns nothing here."""
    return SuccessorRule(timing["dt"], timing["tau_m"], timing["tau_r"], 0.0, 0.0, *_DEFAULT_ADAM[1:], 0, 1)


_DEFAULTS: dict[str, LearningRule] = {"adam": LearningRule("adam", *_DEFAULT_ADAM), "sgd": LearningRule("sgd")}


class LearningRules:
    """The rules that a predictor's training calls have followed, and the settings of the file it came from.

    A network can also learn without its predictor, as under an actor. Its count of Adam's steps then differs from
    `adam_steps`. Plain descent leaves no such trace.
    """

    __slots__ = ("adam_steps", "used", "several", "_kept")

    def __init__(self) -> None:
        self.adam_steps = 0
        # The rule of the last training call, and whether there were others.
        self.used: LearningRule | None = None
        self.several = False
        # The rule of the file, whose settings its optimizer keeps here.
        self._kept: LearningRule | None = None

    @classmethod
    def of_file(cls, rule: LearningRule, adam_steps: int) -> LearningRules:
        """Those of a predictor whose file names this rule. Under Adam it has learned if it took steps."""
        rules = cls()
        rules.adam_steps, rules._kept = adam_steps, rule
        rules.used = None if rule.optimizer == "adam" and not adam_steps else rule
        return rules

    def copy(self) -> LearningRules:
        """The same for a copy of the predictor."""
        rules = LearningRules()
        rules.adam_steps, rules.used, rules.several, rules._kept = self.adam_steps, self.used, self.several, self._kept
        return rules

    def rule(self, optimizer: str) -> LearningRule:
        """The settings with which the predictor learns by this optimizer: those of its file, or else the default ones."""
        if optimizer not in _DEFAULTS:
            raise ValueError("optimizer must be 'adam' or 'sgd'")
        return self._kept if self._kept is not None and self._kept.optimizer == optimizer else _DEFAULTS[optimizer]

    def check_device(self, optimizer: str) -> None:
        """Refuse settings that a GPU does not train predictors with."""
        if self.rule(optimizer) != _DEFAULTS[optimizer]:
            raise ValueError(f"this predictor's file has settings of its own for {optimizer}, which only the CPU trains "
                             "a predictor with")

    def learned(self, optimizer: str, before: int, after: int) -> None:
        """A training call has taken the network from one count of Adam's steps to another."""
        rule = self.rule(optimizer)
        self.several = self.several or before != self.adam_steps or self.used not in (None, rule)
        self.adam_steps, self.used = after, rule

    def to_keep(self, adam_steps: int, optimizer: str | None) -> LearningRule:
        """The rule for a file of the predictor, whose network has taken so many steps of Adam."""
        if optimizer is not None:
            return self.rule(optimizer)
        if self.several or adam_steps != self.adam_steps:
            raise ValueError("the predictor has learned by several optimizers, or its network without it: say with "
                             "optimizer='adam' or optimizer='sgd' which one the file is to go on with")
        return self.used or self._kept or _DEFAULTS["adam"]
