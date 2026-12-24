"""How the settings of a call become the rule by which the library integrates a network and teaches it."""

from __future__ import annotations

from functools import lru_cache
from typing import TYPE_CHECKING, Any

from ._arguments import _alignment, _eta_scale, _finite_fp32, _step_parameters, _weight_keep
from ._descent import _descent
from .networks._dense_network import Rule

if TYPE_CHECKING:
    from collections.abc import Iterable
    from typing import SupportsIndex

    from ._types import Optimizer

# What cannot change once it is given. A tensor of one number can, so its rule is made anew for every call.
_LASTING = frozenset((float, int, bool, str, type(None)))


def network_rule(betas: Iterable[float] | None, *settings: Any) -> Rule:  # noqa: ANN401 - what `_made` takes
    """The rule for these settings, once they are known to be sound. Calls that repeat their settings share one."""
    lasting = _LASTING.issuperset(map(type, settings)) and (
        betas is None or (type(betas) is tuple and _LASTING.issuperset(map(type, betas))))
    return (_kept if lasting else _made)(betas, *settings)


def _made(betas: Iterable[float] | None, dt: float, tau_m: float, tau_r: float, eta: float, eta_backward: float,
          weight_decay: float, optimizer: Optimizer, momentum: float, nesterov: bool, epsilon: float | None, pal_noise: float,
          pal_rate: float, pal_decay: float | None, pal_seed: SupportsIndex, eta_tau: float, threads: int) -> Rule:
    _, dt, tau_m, tau_r, eta = _step_parameters(1, dt, tau_m, tau_r, eta)
    time_rate = _eta_scale(eta_tau, "eta_tau")
    eta_backward = _finite_fp32(eta_backward, "eta_backward")
    _weight_keep(eta, weight_decay)
    # The library counts the steps itself.
    momentum, nesterov, adam = _descent(optimizer, momentum, nesterov, betas, epsilon, 0)
    noise = _alignment(pal_noise, pal_rate, pal_decay, pal_seed, 0)
    return Rule(dt, tau_m, tau_r, eta, weight_decay, momentum, adam["second_decay"], adam["epsilon"], eta_backward,
                noise["deviation"], noise["rate"], noise["decay"], time_rate, nesterov, adam["stepping"], threads, noise["seed"])


# True and 1 are different settings here, though they are equal.
_kept = lru_cache(maxsize=256, typed=True)(_made)
