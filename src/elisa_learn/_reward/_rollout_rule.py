"""How a trainer of rows teaches its network, as the library's functions for policies and critics take it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._arguments import _finite_fp32, _weight_keep
from .._descent import _wanted_moments
from .._owned import at_home
from ..networks._rollout_learner import Rule

if TYPE_CHECKING:
    from .._credit import SignalTrainer
    from .._owned import OwnedNetwork


def acting(trainer: SignalTrainer) -> Rule:
    """The rule by which a trainer's network runs and learns nothing."""
    timing = trainer._timing
    return Rule(timing["dt"], timing["tau_m"], timing["tau_r"], threads=trainer._threads)


def teaching(trainer: SignalTrainer, eta: float) -> tuple[Rule, OwnedNetwork]:
    """The rule by which a trainer teaches at this rate, and its network with room for the moments that this needs."""
    eta, (momentum, nesterov, adam), timing = _finite_fp32(eta, "eta"), trainer._rule, trainer._timing
    _weight_keep(eta, trainer._weight_decay)
    rule = Rule(timing["dt"], timing["tau_m"], timing["tau_r"], eta, trainer._weight_decay, momentum,
                adam["second_decay"], adam["epsilon"], nesterov, adam["stepping"], trainer._threads)
    return rule, at_home(trainer.network, len(_wanted_moments(momentum, adam)))
