"""How a step moves the forward weights and biases, and the moments a layer keeps for it.

Plain descent keeps nothing. Momentum keeps a velocity for each forward
weight and bias. Adam keeps the velocities as each parameter's first moment
and a second moment beside them. The averages belong to the descent that made
them: Adam's where the network counts Adam steps, and else momentum's. Where
another one goes on, the library empties them first.
"""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING

from ._arguments import _buffer, _finite_fp32, _momentum
from ._layers import DenseGLE

if TYPE_CHECKING:
    from collections.abc import Iterable

    from ._types import AdamRule, DescentRule, LayerState

# The moments a layer keeps, in the order checkpoints list them.
_MOMENTS = ("velocity", "second_moment")
_VELOCITY = _MOMENTS[:1]
# Adam's decays and epsilon where a call gives none.
_DEFAULT_BETAS = (0.9, 0.999)
_DEFAULT_EPSILON = 1e-8
# Past this many Adam steps every decay below one has vanished from the bias corrections in FP32,
# so the count the backends take stops there and their 32-bit step counts never overflow.
_ADAM_STEP_LIMIT = 2**31
# The Adam settings of a chunk that does not run Adam.
_QUIET_ADAM: AdamRule = {"stepping": False, "second_decay": 0.0, "epsilon": 0.0, "first_step": 0}


def _descent(optimizer: str, momentum: float, nesterov: bool, betas: Iterable[float] | None, epsilon: float | None,
             adam_steps: int) -> DescentRule:
    """The momentum, Nesterov's flag and the Adam settings every backend takes for one chunk.

    Under Adam the momentum is what the first moments decay by, betas[0],
    and `adam_steps` the Adam steps the network took before the chunk.
    """
    momentum = _momentum(momentum)
    if type(nesterov) is not bool:
        raise TypeError("nesterov expects True or False")
    if optimizer == "sgd":
        if betas is not None or epsilon is not None:
            raise ValueError("betas and epsilon belong to optimizer='adam'")
        if nesterov and momentum == 0.0:
            raise ValueError("nesterov looks ahead along a velocity, so it needs a momentum")
        # The steps say whose averages the network has.
        return momentum, nesterov, {**_QUIET_ADAM, "first_step": min(adam_steps, _ADAM_STEP_LIMIT)} if adam_steps else _QUIET_ADAM
    if optimizer != "adam":
        raise ValueError(f"unknown optimizer {optimizer!r}; choose sgd or adam")
    if momentum != 0.0 or nesterov:
        raise ValueError("momentum and nesterov belong to optimizer='sgd'; under Adam the first moments decay by "
                         "betas[0]")
    if betas is None and epsilon is None:
        first_decay, second_decay, epsilon = _DEFAULT_ADAM
    else:
        first_decay, second_decay = _betas(_DEFAULT_BETAS if betas is None else betas)
        epsilon = _finite_fp32(_DEFAULT_EPSILON if epsilon is None else epsilon, "epsilon")
        if not epsilon > 0:
            raise ValueError("epsilon must be positive")
    return first_decay, False, {"stepping": True, "second_decay": second_decay, "epsilon": epsilon,
                                "first_step": min(adam_steps, _ADAM_STEP_LIMIT)}


def _adam_steps_after(layer: DenseGLE, taken: int, steps: int, adam: AdamRule) -> int:
    """How many Adam steps a network's averages hold after `steps` more by this rule, for a network that `layer` belongs to."""
    return taken + steps if adam["stepping"] else 0 if len(layer.velocity) else taken


def _betas(betas: Iterable[float]) -> tuple[float, ...]:
    """Adam's two decays: finite FP32 numbers from zero up to one."""
    try:
        decays = tuple(betas)
    except TypeError as error:
        raise TypeError("betas expects a pair of numbers") from error
    if len(decays) != 2:
        raise ValueError("betas expects a pair of numbers")
    decays = tuple(_finite_fp32(decay, "betas") for decay in decays)
    if not all(0 <= decay < 1 for decay in decays):
        raise ValueError("betas must each be at least zero and less than one")
    return decays


# Adam's default decays and epsilon in FP32, converted once.
_DEFAULT_ADAM = (*_betas(_DEFAULT_BETAS), _finite_fp32(_DEFAULT_EPSILON, "epsilon"))


def _wanted_moments(momentum: float, adam: AdamRule) -> tuple[str, ...]:
    """The moments a chunk needs: velocities under momentum, and second moments too under Adam."""
    return _MOMENTS if adam["stepping"] else _VELOCITY if momentum != 0.0 else ()


def _moment_count(layer: DenseGLE) -> int:
    """How many values each moment of a layer holds: one per forward weight, then one per bias."""
    return layer.inputs * layer.outputs + layer.outputs


def _is_moment_buffer(layer: DenseGLE, name: str, value: object) -> bool:
    return (type(value) is array and value.typecode == "f") or (
        isinstance(layer, DenseGLE) and layer._owns_packed_view(name, value)
    )


def _restore_moments(layer: DenseGLE, state: LayerState, position: int) -> None:
    """Give a layer built from checkpoint entry `state` the moments the entry keeps."""
    for name in _MOMENTS:
        moments = state.get(name)
        if moments is not None:
            setattr(layer, name, _buffer(moments, _moment_count(layer), f"layers[{position}].{name}"))
    kept = state.get("time_moments")
    if kept is not None:
        moments = layer.time_moments
        moments[:] = _buffer(kept, len(moments), f"layers[{position}].time_moments")  # type: ignore  # a layer that learns times


def _check_moments(layer: DenseGLE, position: int) -> None:
    """Refuse a layer whose moments are neither empty nor one FP32 value per forward weight and bias."""
    expected = _moment_count(layer)
    for name in _MOMENTS:
        part = getattr(layer, name)
        if not _is_moment_buffer(layer, name, part) or (part and len(part) != expected):
            raise ValueError(f"layers[{position}].{name} expects none or {expected} FP32 values")
