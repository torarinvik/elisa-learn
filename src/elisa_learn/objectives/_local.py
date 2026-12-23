"""Representation objectives that neurons follow one step at a time."""

from __future__ import annotations

from array import array
from typing import TYPE_CHECKING, TypedDict

from .._arguments import _finite_fp32
from .._layers import _cpu_backend
from ._objective import Objective
from ._outcomes import _positive

if TYPE_CHECKING:
    from types import ModuleType

    from .._types import Floats, Lent
    from ._objective import Block


class Preferences(TypedDict):
    """How strongly each wish pulls, how fast the averages follow, and where the floor and the target lie."""
    rate: float
    floor: float
    spread: float
    decorrelate: float
    target: float
    homeostasis: float
    sparse: float


class _LocalState(TypedDict):
    """What every neuron keeps for itself, and how many share connections."""
    mean: Lent
    variance: Lent
    lateral: Lent
    group: int


class LocalObjective(Objective):
    """Keep neurons varying, different and quiet using only what each can keep for itself.

    Every neuron keeps a running mean and variance of its rate, and learns a
    connection to the others of its group that follows how they vary
    together. `spread` pushes a neuron's standard deviation up to `floor`,
    `decorrelate` undoes what the connections predict (anti-Hebbian
    inhibition), `homeostasis` holds its mean near `target`, and `sparse` pulls
    its rate to zero. It needs no block of rows, so it also works one step at a
    time.
    """

    def __init__(self, width: int, weight: float = 1.0, *, rate: float = 0.01, floor: float = 1.0, spread: float = 0.0,
                 decorrelate: float = 0.0, target: float = 0.0, homeostasis: float = 0.0, sparse: float = 0.0,
                 group: int | None = None) -> None:
        super().__init__(weight)
        width = int(width)
        group = width if group is None else int(group)
        if width < 1 or group < 1 or width % group:
            raise ValueError("group must divide the width")
        self.wishes: Preferences = {
            "rate": _positive(rate, "rate"), "floor": _positive(floor, "floor"), "spread": _finite_fp32(spread, "spread"),
            "decorrelate": _finite_fp32(decorrelate, "decorrelate"), "target": _finite_fp32(target, "target"),
            "homeostasis": _finite_fp32(homeostasis, "homeostasis"), "sparse": _finite_fp32(sparse, "sparse")}
        lateral = width * group if decorrelate else 0
        self._local: _LocalState = {"mean": array("f", bytes(4 * width)), "variance": array("f", bytes(4 * width)),
                                    "lateral": array("f", bytes(4 * lateral)), "group": group}

    @property
    def stable_rate(self) -> float:
        """The largest learning rate at which the decorrelation is sure to settle, from what it has seen so far."""
        return _cpu_backend().streaming_stable_rate(self._local, abs(self.wishes["decorrelate"] * self.weight))

    def _add(self, backend: ModuleType, block: Block, signals: Floats, weight: float) -> float:
        return backend.streaming_block(self._local, block.rates, block.width, block.batch, self.wishes, weight, signals)
